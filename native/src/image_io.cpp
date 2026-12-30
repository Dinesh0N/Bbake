#include "bbake/image_io.hpp"
#include "bbake/config.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#if BBAKE_HAS_SPNG
#include <spng.h>
#endif
#if BBAKE_HAS_PNG
#include <png.h>
#endif
#if BBAKE_HAS_OPENEXR
#if __has_include(<OpenEXR/ImfChannelList.h>)
#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfOutputFile.h>
#include <OpenEXR/ImfPixelType.h>
#else
#include <ImfChannelList.h>
#include <ImfFrameBuffer.h>
#include <ImfHeader.h>
#include <ImfOutputFile.h>
#include <ImfPixelType.h>
#endif
#if __has_include(<Imath/half.h>)
#include <Imath/half.h>
#else
#include <half.h>
#endif
#endif

namespace bbake {

namespace {

bool write_tga_rgba8(const ImageBuffer& img, const std::string& path, bool is_srgb, std::string* err_out) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err_out) *err_out = "Failed to open TGA for writing: " + path;
        return false;
    }

    const uint16_t w = static_cast<uint16_t>(img.width);
    const uint16_t h = static_cast<uint16_t>(img.height);
    uint8_t header[18]{};
    header[2] = 2; // Uncompressed true-color
    header[12] = static_cast<uint8_t>(w & 0xFF);
    header[13] = static_cast<uint8_t>((w >> 8) & 0xFF);
    header[14] = static_cast<uint8_t>(h & 0xFF);
    header[15] = static_cast<uint8_t>((h >> 8) & 0xFF);
    header[16] = 32; // 32-bit BGRA
    header[17] = 0x08; // 8 alpha bits, bottom-left origin (matches Blender UVs)
    ofs.write(reinterpret_cast<const char*>(header), sizeof(header));

    const std::size_t npix = static_cast<std::size_t>(img.width) * img.height;
    std::vector<float> tmp;
    const float* src = img.data.data();
    if (is_srgb) {
        tmp = img.data;
        simd::linear_to_srgb(tmp.data(), npix);
        src = tmp.data();
    }

    std::vector<uint8_t> u8(npix * 4);
    simd::float_to_u8(src, u8.data(), npix * 4);
    // Swizzle RGBA -> BGRA
    for (std::size_t i = 0; i < npix; ++i) {
        std::swap(u8[i * 4 + 0], u8[i * 4 + 2]);
    }
    ofs.write(reinterpret_cast<const char*>(u8.data()), static_cast<std::streamsize>(u8.size()));
    return static_cast<bool>(ofs);
}

bool write_png(const ImageBuffer& img, const std::string& path, bool bits16, bool is_srgb, std::string* err_out) {
    const std::size_t npix = static_cast<std::size_t>(img.width) * img.height;
    std::vector<float> tmp;
    const float* src = img.data.data();
    if (is_srgb) {
        tmp = img.data;
        simd::linear_to_srgb(tmp.data(), npix);
        src = tmp.data();
    }

#if BBAKE_HAS_SPNG
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        if (err_out) *err_out = "Failed to open PNG for writing: " + path;
        return false;
    }
    spng_ctx* ctx = spng_ctx_new(SPNG_CTX_ENCODER);
    spng_set_png_file(ctx, fp);
    spng_ihdr ihdr{};
    ihdr.width = img.width;
    ihdr.height = img.height;
    ihdr.color_type = SPNG_COLOR_TYPE_TRUECOLOR_ALPHA;
    ihdr.bit_depth = bits16 ? 16 : 8;
    spng_set_ihdr(ctx, &ihdr);
    spng_set_option(ctx, SPNG_IMG_COMPRESSION_LEVEL, 3); // Fast compression

    int ret = SPNG_OK;
    // Flip vertically so row 0 is top (PNG convention) while Blender/bake UV row 0 is bottom.
    if (bits16) {
        std::vector<uint16_t> buf(npix * 4);
        for (uint32_t y = 0; y < img.height; ++y) {
            const float* src_row = src + static_cast<std::size_t>(img.height - 1 - y) * img.width * 4;
            uint16_t* dst_row = buf.data() + static_cast<std::size_t>(y) * img.width * 4;
            simd::float_to_u16(src_row, dst_row, static_cast<std::size_t>(img.width) * 4);
            // PNG stores 16-bit big-endian
            for (std::size_t k = 0; k < static_cast<std::size_t>(img.width) * 4; ++k) {
                const uint16_t v = dst_row[k];
                dst_row[k] = static_cast<uint16_t>((v >> 8) | (v << 8));
            }
        }
        ret = spng_encode_image(ctx, buf.data(), buf.size() * sizeof(uint16_t),
                                SPNG_FMT_PNG, SPNG_ENCODE_FINALIZE);
    } else {
        std::vector<uint8_t> buf(npix * 4);
        for (uint32_t y = 0; y < img.height; ++y) {
            const float* src_row = src + static_cast<std::size_t>(img.height - 1 - y) * img.width * 4;
            uint8_t* dst_row = buf.data() + static_cast<std::size_t>(y) * img.width * 4;
            simd::float_to_u8(src_row, dst_row, static_cast<std::size_t>(img.width) * 4);
        }
        ret = spng_encode_image(ctx, buf.data(), buf.size(),
                                SPNG_FMT_PNG, SPNG_ENCODE_FINALIZE);
    }

    spng_ctx_free(ctx);
    std::fclose(fp);
    if (ret != SPNG_OK && err_out) *err_out = std::string("libspng encode error: ") + spng_strerror(ret);
    return ret == SPNG_OK;
#elif BBAKE_HAS_PNG
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        if (err_out) *err_out = "Failed to open PNG for writing: " + path;
        return false;
    }
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    if (!png || !info || setjmp(png_jmpbuf(png))) {
        if (png) png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        if (err_out) *err_out = "libpng write failed: " + path;
        return false;
    }
    png_init_io(png, fp);
    png_set_compression_level(png, 3);
    png_set_IHDR(png, info, img.width, img.height, bits16 ? 16 : 8,
                 PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    if (bits16) {
        png_set_swap(png);
        std::vector<uint16_t> row(img.width * 4);
        for (uint32_t y = 0; y < img.height; ++y) {
            const float* src_row = src + static_cast<std::size_t>(img.height - 1 - y) * img.width * 4;
            simd::float_to_u16(src_row, row.data(), row.size());
            png_write_row(png, reinterpret_cast<png_bytep>(row.data()));
        }
    } else {
        std::vector<uint8_t> row(img.width * 4);
        for (uint32_t y = 0; y < img.height; ++y) {
            const float* src_row = src + static_cast<std::size_t>(img.height - 1 - y) * img.width * 4;
            simd::float_to_u8(src_row, row.data(), row.size());
            png_write_row(png, row.data());
        }
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
#else
    return write_tga_rgba8(img, path, is_srgb, err_out);
#endif
}

bool write_exr(const ImageBuffer& img, const std::string& path, bool half_float, std::string* err_out) {
#if BBAKE_HAS_OPENEXR
    try {
        const int w = static_cast<int>(img.width);
        const int h = static_cast<int>(img.height);
        Imf::Header header(w, h);
        header.compression() = Imf::ZIP_COMPRESSION;
        const Imf::PixelType pt = half_float ? Imf::HALF : Imf::FLOAT;
        header.channels().insert("R", Imf::Channel(pt));
        header.channels().insert("G", Imf::Channel(pt));
        header.channels().insert("B", Imf::Channel(pt));
        header.channels().insert("A", Imf::Channel(pt));

        Imf::OutputFile file(path.c_str(), header);
        Imf::FrameBuffer fb;
        const std::size_t npix = static_cast<std::size_t>(w) * h;

        if (half_float) {
            std::vector<Imath::half> r(npix), g(npix), b(npix), a(npix);
            for (int y = 0; y < h; ++y) {
                const float* row = img.data.data() + static_cast<std::size_t>(h - 1 - y) * w * 4;
                const std::size_t dst_off = static_cast<std::size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    r[dst_off + x] = static_cast<Imath::half>(row[x * 4 + 0]);
                    g[dst_off + x] = static_cast<Imath::half>(row[x * 4 + 1]);
                    b[dst_off + x] = static_cast<Imath::half>(row[x * 4 + 2]);
                    a[dst_off + x] = static_cast<Imath::half>(row[x * 4 + 3]);
                }
            }
            const std::size_t xs = sizeof(Imath::half);
            const std::size_t ys = xs * w;
            fb.insert("R", Imf::Slice(Imf::HALF, reinterpret_cast<char*>(r.data()), xs, ys));
            fb.insert("G", Imf::Slice(Imf::HALF, reinterpret_cast<char*>(g.data()), xs, ys));
            fb.insert("B", Imf::Slice(Imf::HALF, reinterpret_cast<char*>(b.data()), xs, ys));
            fb.insert("A", Imf::Slice(Imf::HALF, reinterpret_cast<char*>(a.data()), xs, ys));
            file.setFrameBuffer(fb);
            file.writePixels(h);
        } else {
            std::vector<float> r(npix), g(npix), b(npix), a(npix);
            for (int y = 0; y < h; ++y) {
                const float* row = img.data.data() + static_cast<std::size_t>(h - 1 - y) * w * 4;
                const std::size_t dst_off = static_cast<std::size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    r[dst_off + x] = row[x * 4 + 0];
                    g[dst_off + x] = row[x * 4 + 1];
                    b[dst_off + x] = row[x * 4 + 2];
                    a[dst_off + x] = row[x * 4 + 3];
                }
            }
            const std::size_t xs = sizeof(float);
            const std::size_t ys = xs * w;
            fb.insert("R", Imf::Slice(Imf::FLOAT, reinterpret_cast<char*>(r.data()), xs, ys));
            fb.insert("G", Imf::Slice(Imf::FLOAT, reinterpret_cast<char*>(g.data()), xs, ys));
            fb.insert("B", Imf::Slice(Imf::FLOAT, reinterpret_cast<char*>(b.data()), xs, ys));
            fb.insert("A", Imf::Slice(Imf::FLOAT, reinterpret_cast<char*>(a.data()), xs, ys));
            file.setFrameBuffer(fb);
            file.writePixels(h);
        }
        return true;
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("OpenEXR write error: ") + e.what();
        return false;
    }
#else
    return write_tga_rgba8(img, path, false, err_out);
#endif
}

} // namespace

bool save_image_file(const ImageBuffer& img,
                     const std::string& path,
                     ImageFormat format,
                     bool is_srgb,
                     std::string* err_out) {
    if (img.empty()) {
        if (err_out) *err_out = "Cannot save empty image buffer";
        return false;
    }
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    switch (format) {
        case ImageFormat::PNG8:   return write_png(img, path, false, is_srgb, err_out);
        case ImageFormat::PNG16:  return write_png(img, path, true,  is_srgb, err_out);
        case ImageFormat::EXR16F: return write_exr(img, path, true,  err_out);
        case ImageFormat::EXR32F: return write_exr(img, path, false, err_out);
        case ImageFormat::TGA8:   return write_tga_rgba8(img, path, is_srgb, err_out);
    }
    return false;
}

struct AsyncImageWriter::Impl {
    struct Job {
        ImageBuffer img;
        std::string path;
        ImageFormat format;
        bool is_srgb;
        std::promise<bool> promise;
    };

    std::vector<std::thread> threads;
    std::mutex mtx;
    std::condition_variable cv;
    std::queue<Job> queue;
    bool stopping = false;
    std::vector<std::string> done_paths;

    explicit Impl(uint32_t workers) {
        const uint32_t n = std::max<uint32_t>(1u, workers);
        threads.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            threads.emplace_back([this]() { worker_loop(); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
        }
        cv.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this]() { return stopping || !queue.empty(); });
                if (stopping && queue.empty()) return;
                job = std::move(queue.front());
                queue.pop();
            }
            const bool ok = save_image_file(job.img, job.path, job.format, job.is_srgb, nullptr);
            if (ok) {
                std::lock_guard<std::mutex> lk(mtx);
                done_paths.push_back(job.path);
            }
            job.promise.set_value(ok);
        }
    }
};

AsyncImageWriter::AsyncImageWriter(uint32_t workers) : impl_(std::make_unique<Impl>(workers)) {}
AsyncImageWriter::~AsyncImageWriter() = default;

std::future<bool> AsyncImageWriter::enqueue(ImageBuffer img,
                                            std::string path,
                                            ImageFormat format,
                                            bool is_srgb) {
    Impl::Job job{std::move(img), std::move(path), format, is_srgb, {}};
    std::future<bool> fut = job.promise.get_future();
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        impl_->queue.push(std::move(job));
    }
    impl_->cv.notify_one();
    return fut;
}

void AsyncImageWriter::wait_all() {
    impl_.reset();
}

std::vector<std::string> AsyncImageWriter::completed_paths() {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->done_paths;
}

} // namespace bbake
