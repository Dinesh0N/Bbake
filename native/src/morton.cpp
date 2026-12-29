#include "bbake/morton.hpp"

#include <algorithm>

namespace bbake {

std::vector<BakeTile> build_morton_tiles(uint32_t width, uint32_t height, uint32_t tile_size) {
    if (width == 0 || height == 0) return {};
    const uint32_t ts = std::max<uint32_t>(8u, tile_size);
    const uint32_t nx = (width + ts - 1u) / ts;
    const uint32_t ny = (height + ts - 1u) / ts;

    std::vector<BakeTile> tiles;
    tiles.reserve(static_cast<std::size_t>(nx) * ny);

    for (uint32_t ty = 0; ty < ny; ++ty) {
        const uint32_t y0 = ty * ts;
        const uint32_t h  = std::min(ts, height - y0);
        for (uint32_t tx = 0; tx < nx; ++tx) {
            const uint32_t x0 = tx * ts;
            const uint32_t w  = std::min(ts, width - x0);
            tiles.push_back(BakeTile{
                .x0 = x0,
                .y0 = y0,
                .w  = w,
                .h  = h,
                .morton_key = morton_encode_2d(tx, ty),
            });
        }
    }

    std::sort(tiles.begin(), tiles.end(), [](const BakeTile& a, const BakeTile& b) {
        return a.morton_key < b.morton_key;
    });
    return tiles;
}

} // namespace bbake
