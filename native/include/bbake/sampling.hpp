#pragma once

#include "bbake/mesh_soa.hpp"
#include "bbake/types.hpp"

#include <cmath>
#include <cstdint>
#include <numbers>

namespace bbake {

inline float halton(uint32_t index, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

// Fast integer hash (PCG-style) for per-pixel Cranley-Patterson rotation / blue-noise decorrelation.
inline uint32_t hash_u32(uint32_t x) noexcept {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return x;
}

inline float hash_to_float(uint32_t h) noexcept {
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// R2 low-discrepancy quasirandom sequence (Martin Roberts) for blue-noise-like 2D stratification.
inline void r2_blue_noise_2d(uint32_t index, uint32_t px, uint32_t py, float& u, float& v) noexcept {
    constexpr float g = 1.32471795724474602596f;
    constexpr float a1 = 1.0f / g;
    constexpr float a2 = 1.0f / (g * g);
    const float jitter_x = hash_to_float(hash_u32(px * 73856093u ^ py * 19349663u));
    const float jitter_y = hash_to_float(hash_u32(px * 83492791u ^ py * 2971215073u));
    u = std::fmod(jitter_x + a1 * static_cast<float>(index + 1), 1.0f);
    v = std::fmod(jitter_y + a2 * static_cast<float>(index + 1), 1.0f);
}

inline void sample_2d(SamplingPattern pattern, uint32_t sample_idx, uint32_t px, uint32_t py, float& u, float& v) noexcept {
    if (pattern == SamplingPattern::BlueNoise) {
        r2_blue_noise_2d(sample_idx, px, py, u, v);
        return;
    }
    const float rot_x = hash_to_float(hash_u32(px * 1597334677u ^ py * 3812015801u));
    const float rot_y = hash_to_float(hash_u32(px * 2798796415u ^ py * 198491317u));
    u = std::fmod(halton(sample_idx + 1, 2) + rot_x, 1.0f);
    v = std::fmod(halton(sample_idx + 1, 3) + rot_y, 1.0f);
}

// Build orthonormal tangent frame around unit vector N (Duff et al. branchless ONB).
inline void build_onb(const Vec3& n, Vec3& b1, Vec3& b2) noexcept {
    const float sign = std::copysign(1.0f, n.z);
    const float a = -1.0f / (sign + n.z);
    const float b = n.x * n.y * a;
    b1 = {1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x};
    b2 = {b, sign + n.y * n.y * a, -n.y};
}

// Cosine-weighted hemisphere direction in world space oriented along normal n.
inline Vec3 cosine_sample_hemisphere(float u1, float u2, const Vec3& n) noexcept {
    const float r = std::sqrt(u1);
    const float phi = 2.0f * std::numbers::pi_v<float> * u2;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
    Vec3 t, b;
    build_onb(n, t, b);
    return normalize_safe(t * x + b * y + n * z, n);
}

} // namespace bbake
