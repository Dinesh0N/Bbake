#pragma once

#include <cstdint>
#include <vector>

namespace bbake {

struct BakeTile {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t w  = 0;
    uint32_t h  = 0;
    uint32_t morton_key = 0;
};

// Spread bits of a 16-bit integer for 2D Morton (Z-order) encoding.
constexpr uint32_t morton_part1by1(uint32_t x) noexcept {
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

constexpr uint32_t morton_encode_2d(uint32_t x, uint32_t y) noexcept {
    return morton_part1by1(x) | (morton_part1by1(y) << 1);
}

// Generate cache-sized tiles ordered along a Morton Z-order curve for peak L1/L2 ray coherence.
std::vector<BakeTile> build_morton_tiles(uint32_t width, uint32_t height, uint32_t tile_size);

} // namespace bbake
