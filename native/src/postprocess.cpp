#include "bbake/postprocess.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#if BBAKE_HAS_TBB
#include <tbb/parallel_for.h>
#endif

namespace bbake {

void material_id_to_rgb(uint32_t mat_id, float out_rgb[3]) noexcept {
    // Golden-ratio conjugate hue spacing gives maximally distinct deterministic colors.
    constexpr float kGolden = 0.618033988749895f;
    const float h = std::fmod(static_cast<float>(mat_id + 1u) * kGolden, 1.0f);
    const float s = (mat_id % 2u == 0u) ? 0.78f : 0.92f;
    const float v = (mat_id % 3u == 0u) ? 0.95f : ((mat_id % 3u == 1u) ? 0.80f : 0.68f);

    const float c = v * s;
    const float hp = h * 6.0f;
    const float x = c * (1.0f - std::fabs(std::fmod(hp, 2.0f) - 1.0f));
    const float m = v - c;

    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (hp < 1.0f)      { r = c; g = x; b = 0.0f; }
    else if (hp < 2.0f) { r = x; g = c; b = 0.0f; }
    else if (hp < 3.0f) { r = 0.0f; g = c; b = x; }
    else if (hp < 4.0f) { r = 0.0f; g = x; b = c; }
    else if (hp < 5.0f) { r = x; g = 0.0f; b = c; }
    else                { r = c; g = 0.0f; b = x; }

    out_rgb[0] = r + m;
    out_rgb[1] = g + m;
    out_rgb[2] = b + m;
}

void apply_normal_convention(ImageBuffer& normal_ts, NormalConvention conv) {
    if (normal_ts.empty() || conv == NormalConvention::OpenGL) return;
    const std::size_t npix = static_cast<std::size_t>(normal_ts.width) * normal_ts.height;
    simd::flip_normal_y(normal_ts.data.data(), npix);
}

void invert_image_rgb(ImageBuffer& img) {
    if (img.empty() || img.channels < 4) return;
    const std::size_t npix = static_cast<std::size_t>(img.width) * img.height;
    std::vector<float> tmp(img.data.size());
    simd::invert_channel(img.data.data(), tmp.data(), npix);
    img.data.swap(tmp);
}

void multiply_diffuse_ao(ImageBuffer& diffuse, const ImageBuffer& ao, float strength) {
    if (diffuse.empty() || ao.empty()) return;
    if (diffuse.width != ao.width || diffuse.height != ao.height) return;
    const std::size_t npix = static_cast<std::size_t>(diffuse.width) * diffuse.height;
    simd::multiply_ao(diffuse.data.data(), ao.data.data(), npix, std::clamp(strength, 0.0f, 1.0f));
}

ImageBuffer downsample_box(const ImageBuffer& src, uint32_t factor) {
    if (src.empty() || factor <= 1) return src;
    const uint32_t dst_w = std::max<uint32_t>(1u, src.width / factor);
    const uint32_t dst_h = std::max<uint32_t>(1u, src.height / factor);
    const uint32_t ch = src.channels;
    ImageBuffer dst;
    dst.allocate(dst_w, dst_h, ch, 0.0f);
    const float inv_area = 1.0f / static_cast<float>(factor * factor);

    auto row_fn = [&](uint32_t dy) {
        const uint32_t sy0 = dy * factor;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const uint32_t sx0 = dx * factor;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t oy = 0; oy < factor; ++oy) {
                const std::size_t row = static_cast<std::size_t>(sy0 + oy) * src.width;
                for (uint32_t ox = 0; ox < factor; ++ox) {
                    const std::size_t sidx = (row + sx0 + ox) * ch;
                    for (uint32_t c = 0; c < std::min<uint32_t>(ch, 4u); ++c) {
                        acc[c] += src.data[sidx + c];
                    }
                }
            }
            const std::size_t didx = (static_cast<std::size_t>(dy) * dst_w + dx) * ch;
            for (uint32_t c = 0; c < std::min<uint32_t>(ch, 4u); ++c) {
                dst.data[didx + c] = acc[c] * inv_area;
            }
        }
    };

#if BBAKE_HAS_TBB
    tbb::parallel_for(uint32_t{0}, dst_h, row_fn);
#else
    for (uint32_t y = 0; y < dst_h; ++y) row_fn(y);
#endif
    return dst;
}

std::vector<uint8_t> downsample_mask(const std::vector<uint8_t>& mask, uint32_t src_w, uint32_t src_h, uint32_t factor) {
    if (mask.empty() || factor <= 1) return mask;
    const uint32_t dst_w = std::max<uint32_t>(1u, src_w / factor);
    const uint32_t dst_h = std::max<uint32_t>(1u, src_h / factor);
    std::vector<uint8_t> dst(static_cast<std::size_t>(dst_w) * dst_h, 0);
    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const uint32_t sy0 = dy * factor;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const uint32_t sx0 = dx * factor;
            uint8_t hit = 0;
            for (uint32_t oy = 0; oy < factor && !hit; ++oy) {
                const std::size_t row = static_cast<std::size_t>(sy0 + oy) * src_w;
                for (uint32_t ox = 0; ox < factor; ++ox) {
                    if (mask[row + sx0 + ox]) { hit = 1; break; }
                }
            }
            dst[static_cast<std::size_t>(dy) * dst_w + dx] = hit;
        }
    }
    return dst;
}

void bilateral_denoise(ImageBuffer& img, const std::vector<uint8_t>& coverage_mask, float strength) {
    if (img.empty() || strength <= 1e-4f || img.channels < 4) return;
    const int32_t w = static_cast<int32_t>(img.width);
    const int32_t h = static_cast<int32_t>(img.height);
    const bool use_mask = (coverage_mask.size() == static_cast<std::size_t>(w) * h);
    const float s = std::clamp(strength, 0.0f, 1.0f);
    const int32_t radius = (s > 0.6f) ? 2 : 1;
    const float sigma_s2 = 2.0f * (0.8f + s * 1.6f) * (0.8f + s * 1.6f);
    const float sigma_r2 = 2.0f * (0.04f + s * 0.14f) * (0.04f + s * 0.14f);

    const std::vector<float> src = img.data;
    float* dst = img.data.data();

    auto row_fn = [&](int32_t y) {
        for (int32_t x = 0; x < w; ++x) {
            const std::size_t pidx = static_cast<std::size_t>(y) * w + x;
            if (use_mask && !coverage_mask[pidx]) continue;
            const std::size_t o = pidx * 4;
            const float c0 = src[o + 0];
            const float c1 = src[o + 1];
            const float c2 = src[o + 2];

            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, wsum = 0.0f;
            for (int32_t dy = -radius; dy <= radius; ++dy) {
                const int32_t ny = y + dy;
                if (ny < 0 || ny >= h) continue;
                for (int32_t dx = -radius; dx <= radius; ++dx) {
                    const int32_t nx = x + dx;
                    if (nx < 0 || nx >= w) continue;
                    const std::size_t nidx = static_cast<std::size_t>(ny) * w + nx;
                    if (use_mask && !coverage_mask[nidx]) continue;
                    const std::size_t no = nidx * 4;
                    const float n0 = src[no + 0];
                    const float n1 = src[no + 1];
                    const float n2 = src[no + 2];
                    const float d_spat = static_cast<float>(dx * dx + dy * dy);
                    const float dr = (n0 - c0) * (n0 - c0) + (n1 - c1) * (n1 - c1) + (n2 - c2) * (n2 - c2);
                    const float weight = std::exp(-d_spat / sigma_s2 - dr / sigma_r2);
                    sum0 += n0 * weight;
                    sum1 += n1 * weight;
                    sum2 += n2 * weight;
                    wsum += weight;
                }
            }
            if (wsum > 1e-6f) {
                const float inv_w = 1.0f / wsum;
                dst[o + 0] = c0 * (1.0f - s) + (sum0 * inv_w) * s;
                dst[o + 1] = c1 * (1.0f - s) + (sum1 * inv_w) * s;
                dst[o + 2] = c2 * (1.0f - s) + (sum2 * inv_w) * s;
            }
        }
    };

#if BBAKE_HAS_TBB
    tbb::parallel_for(int32_t{0}, h, row_fn);
#else
    for (int32_t y = 0; y < h; ++y) row_fn(y);
#endif
}

ImageBuffer pack_channels(const std::unordered_map<std::string, const ImageBuffer*>& maps,
                          const ChannelPackSpec& spec,
                          uint32_t width,
                          uint32_t height) {
    ImageBuffer out;
    out.allocate(width, height, 4, 1.0f);
    const std::size_t npix = static_cast<std::size_t>(width) * height;

    auto find_map = [&](const std::string& key) -> const float* {
        if (key.empty() || key == "None") return nullptr;
        auto it = maps.find(key);
        if (it == maps.end() || !it->second || it->second->empty()) return nullptr;
        if (it->second->width != width || it->second->height != height) return nullptr;
        return it->second->data.data();
    };

    const float* src[4] = {
        find_map(spec.r_source),
        find_map(spec.g_source),
        find_map(spec.b_source),
        find_map(spec.a_source),
    };
    const float defs[4] = {spec.default_r, spec.default_g, spec.default_b, spec.default_a};
    const bool  invs[4] = {spec.invert_r, spec.invert_g, spec.invert_b, spec.invert_a};

    float* dst = out.data.data();
    for (std::size_t i = 0; i < npix; ++i) {
        const std::size_t o = i * 4;
        for (int c = 0; c < 4; ++c) {
            float val = src[c] ? src[c][o] : defs[c];
            if (invs[c]) val = 1.0f - val;
            dst[o + c] = std::clamp(val, 0.0f, 1.0f);
        }
    }
    return out;
}

} // namespace bbake
