#include "bbake/jfa.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

#if BBAKE_HAS_TBB
#include <tbb/parallel_for.h>
#endif

namespace bbake {

namespace {

struct SeedCoord {
    int32_t x = -1;
    int32_t y = -1;
};

inline void jfa_step_row(int32_t y, int32_t w, int32_t h, int32_t step,
                         const SeedCoord* in, SeedCoord* out) noexcept {
    const int32_t row_off = y * w;
    for (int32_t x = 0; x < w; ++x) {
        SeedCoord best = in[row_off + x];
        int64_t best_d2 = (best.x >= 0)
            ? (static_cast<int64_t>(x - best.x) * (x - best.x) +
               static_cast<int64_t>(y - best.y) * (y - best.y))
            : INT64_MAX;

        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = y + dy * step;
            if (ny < 0 || ny >= h) continue;
            const int32_t nrow = ny * w;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int32_t nx = x + dx * step;
                if (nx < 0 || nx >= w) continue;
                const SeedCoord s = in[nrow + nx];
                if (s.x < 0) continue;
                const int64_t ddx = x - s.x;
                const int64_t ddy = y - s.y;
                const int64_t d2 = ddx * ddx + ddy * ddy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = s;
                }
            }
        }
        out[row_off + x] = best;
    }
}

} // namespace

void jfa_dilate_batch(std::vector<ImageBuffer*> images,
                      const std::vector<uint8_t>& coverage_mask,
                      uint32_t width,
                      uint32_t height,
                      uint32_t padding_px) {
    if (images.empty() || padding_px == 0 || width == 0 || height == 0) return;
    const std::size_t npix = static_cast<std::size_t>(width) * height;
    if (coverage_mask.size() != npix) return;

    std::vector<SeedCoord> buf_a(npix);
    std::vector<SeedCoord> buf_b(npix);

    // Initialize Voronoi seeds from baked UV island coverage mask.
    for (uint32_t y = 0; y < height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        for (uint32_t x = 0; x < width; ++x) {
            if (coverage_mask[row + x]) {
                buf_a[row + x] = {static_cast<int32_t>(x), static_cast<int32_t>(y)};
            } else {
                buf_a[row + x] = {-1, -1};
            }
        }
    }

    // Round padding up to next power of 2 for exact Voronoi jump-flooding passes: O(log P).
    int32_t step = 1;
    while (step * 2 <= static_cast<int32_t>(padding_px)) step *= 2;

    const int32_t w = static_cast<int32_t>(width);
    const int32_t h = static_cast<int32_t>(height);

    SeedCoord* src = buf_a.data();
    SeedCoord* dst = buf_b.data();

    for (; step >= 1; step /= 2) {
#if BBAKE_HAS_TBB
        tbb::parallel_for(int32_t{0}, h, [&](int32_t y) {
            jfa_step_row(y, w, h, step, src, dst);
        });
#else
        for (int32_t y = 0; y < h; ++y) {
            jfa_step_row(y, w, h, step, src, dst);
        }
#endif
        std::swap(src, dst);
    }

    // Scatter nearest island texel into gutter pixels within padding_px radius across ALL maps!
    const int64_t max_d2 = static_cast<int64_t>(padding_px) * padding_px;
    for (ImageBuffer* img : images) {
        if (!img || img->empty() || img->width != width || img->height != height) continue;
        const uint32_t ch = img->channels;
        float* px = img->data.data();

#if BBAKE_HAS_TBB
        tbb::parallel_for(int32_t{0}, h, [&](int32_t y) {
#else
        for (int32_t y = 0; y < h; ++y) {
#endif
            const std::size_t row = static_cast<std::size_t>(y) * width;
            for (int32_t x = 0; x < w; ++x) {
                const std::size_t idx = row + x;
                if (coverage_mask[idx]) continue;
                const SeedCoord s = src[idx];
                if (s.x < 0) continue;
                const int64_t dx = x - s.x;
                const int64_t dy = y - s.y;
                if (dx * dx + dy * dy <= max_d2) {
                    const std::size_t src_idx = (static_cast<std::size_t>(s.y) * width + s.x) * ch;
                    const std::size_t dst_idx = idx * ch;
                    for (uint32_t c = 0; c < ch; ++c) {
                        px[dst_idx + c] = px[src_idx + c];
                    }
                }
            }
#if BBAKE_HAS_TBB
        });
#else
        }
#endif
    }
}

void jfa_dilate(ImageBuffer& image, const std::vector<uint8_t>& coverage_mask, uint32_t padding_px) {
    std::vector<ImageBuffer*> list{&image};
    jfa_dilate_batch(list, coverage_mask, image.width, image.height, padding_px);
}

} // namespace bbake
