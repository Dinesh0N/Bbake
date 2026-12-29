#pragma once

#include "bbake/types.hpp"

#include <future>
#include <memory>
#include <string>
#include <vector>

namespace bbake {

// Synchronous single-image save using libspng/libpng, OpenEXR, or TGA writer.
bool save_image_file(const ImageBuffer& img,
                     const std::string& path,
                     ImageFormat format,
                     bool is_srgb = false,
                     std::string* err_out = nullptr);

// Asynchronous background encoding worker pool so disk I/O never stalls the next bake set/tile.
class AsyncImageWriter {
public:
    explicit AsyncImageWriter(uint32_t workers = 2);
    ~AsyncImageWriter();

    AsyncImageWriter(const AsyncImageWriter&) = delete;
    AsyncImageWriter& operator=(const AsyncImageWriter&) = delete;

    std::future<bool> enqueue(ImageBuffer img,
                              std::string path,
                              ImageFormat format,
                              bool is_srgb = false);

    void wait_all();
    std::vector<std::string> completed_paths();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bbake
