#pragma once

#include "bbake/memory.hpp"

#include <cmath>
#include <cstdint>
#include <span>

namespace bbake {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(const Vec3& b) const noexcept { return {x + b.x, y + b.y, z + b.z}; }
    constexpr Vec3 operator-(const Vec3& b) const noexcept { return {x - b.x, y - b.y, z - b.z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3& operator+=(const Vec3& b) noexcept { x += b.x; y += b.y; z += b.z; return *this; }
};

inline constexpr float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float length(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

inline Vec3 normalize_safe(const Vec3& v, const Vec3& fallback = {0.0f, 0.0f, 1.0f}) noexcept {
    const float len2 = dot(v, v);
    if (len2 <= 1e-18f || !std::isfinite(len2)) return fallback;
    const float inv = 1.0f / std::sqrt(len2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

// 64-byte aligned Structure-of-Arrays (SoA) mesh storage for AVX2/AVX-512 cache-line throughput.
struct MeshSoA {
    // Vertex positions (SoA)
    AlignedVector<float> px, py, pz;
    // Per-vertex normals (SoA, optional — computed if absent)
    AlignedVector<float> nx, ny, nz;
    // Per-vertex tangents + bitangent sign (SoA, optional)
    AlignedVector<float> tx, ty, tz, tsign;
    // Per-vertex or per-corner UVs (if corner UVs present, size == num_tris * 3)
    AlignedVector<float> u, v;
    bool corner_uvs = false;

    // Optional per-corner vertex colors (RGBA, size == num_tris * 3)
    AlignedVector<float> cr, cg, cb, ca;
    bool has_vertex_color = false;

    // Triangle index buffer (length == num_tris * 3)
    AlignedVector<uint32_t> indices;
    // Per-triangle material ID (length == num_tris)
    AlignedVector<uint32_t> material_ids;

    // Optional per-triangle smooth normal indices (if corner normals provided)
    AlignedVector<float> cnx, cny, cnz;
    bool corner_normals = false;

    std::size_t num_vertices() const noexcept { return px.size(); }
    std::size_t num_triangles() const noexcept { return indices.size() / 3; }

    Vec3 vertex_pos(uint32_t i) const noexcept { return {px[i], py[i], pz[i]}; }
    Vec3 vertex_normal(uint32_t i) const noexcept {
        return i < nx.size() ? Vec3{nx[i], ny[i], nz[i]} : Vec3{0.0f, 0.0f, 1.0f};
    }

    Vec3 interp_normal(uint32_t tri, float bu, float bv) const noexcept {
        const float bw = 1.0f - bu - bv;
        if (corner_normals) {
            const std::size_t b = static_cast<std::size_t>(tri) * 3;
            return normalize_safe({
                cnx[b] * bw + cnx[b + 1] * bu + cnx[b + 2] * bv,
                cny[b] * bw + cny[b + 1] * bu + cny[b + 2] * bv,
                cnz[b] * bw + cnz[b + 1] * bu + cnz[b + 2] * bv
            });
        }
        const uint32_t i0 = indices[tri * 3 + 0];
        const uint32_t i1 = indices[tri * 3 + 1];
        const uint32_t i2 = indices[tri * 3 + 2];
        if (nx.size() == px.size()) {
            return normalize_safe({
                nx[i0] * bw + nx[i1] * bu + nx[i2] * bv,
                ny[i0] * bw + ny[i1] * bu + ny[i2] * bv,
                nz[i0] * bw + nz[i1] * bu + nz[i2] * bv
            });
        }
        const Vec3 p0 = vertex_pos(i0);
        const Vec3 p1 = vertex_pos(i1);
        const Vec3 p2 = vertex_pos(i2);
        return normalize_safe(cross(p1 - p0, p2 - p0));
    }

    void interp_uv(uint32_t tri, float bu, float bv, float& out_u, float& out_v) const noexcept {
        if (u.empty()) { out_u = 0.0f; out_v = 0.0f; return; }
        const float bw = 1.0f - bu - bv;
        if (corner_uvs) {
            const std::size_t b = static_cast<std::size_t>(tri) * 3;
            out_u = u[b] * bw + u[b + 1] * bu + u[b + 2] * bv;
            out_v = v[b] * bw + v[b + 1] * bu + v[b + 2] * bv;
        } else {
            const uint32_t i0 = indices[tri * 3 + 0];
            const uint32_t i1 = indices[tri * 3 + 1];
            const uint32_t i2 = indices[tri * 3 + 2];
            out_u = u[i0] * bw + u[i1] * bu + u[i2] * bv;
            out_v = v[i0] * bw + v[i1] * bu + v[i2] * bv;
        }
    }

    void interp_vcol(uint32_t tri, float bu, float bv, float out_rgba[4]) const noexcept {
        if (!has_vertex_color) {
            out_rgba[0] = out_rgba[1] = out_rgba[2] = out_rgba[3] = 1.0f;
            return;
        }
        const float bw = 1.0f - bu - bv;
        const std::size_t b = static_cast<std::size_t>(tri) * 3;
        if (b + 2 < cr.size()) {
            out_rgba[0] = cr[b] * bw + cr[b + 1] * bu + cr[b + 2] * bv;
            out_rgba[1] = cg[b] * bw + cg[b + 1] * bu + cg[b + 2] * bv;
            out_rgba[2] = cb[b] * bw + cb[b + 1] * bu + cb[b + 2] * bv;
            out_rgba[3] = ca[b] * bw + ca[b + 1] * bu + ca[b + 2] * bv;
        } else {
            const uint32_t i0 = indices[b + 0];
            const uint32_t i1 = indices[b + 1];
            const uint32_t i2 = indices[b + 2];
            out_rgba[0] = cr[i0] * bw + cr[i1] * bu + cr[i2] * bv;
            out_rgba[1] = cg[i0] * bw + cg[i1] * bu + cg[i2] * bv;
            out_rgba[2] = cb[i0] * bw + cb[i1] * bu + cb[i2] * bv;
            out_rgba[3] = ca[i0] * bw + ca[i1] * bu + ca[i2] * bv;
        }
    }

    // Build smooth vertex normals if absent, and tangent basis via MikkTSpace-compatible UV derivatives.
    void ensure_normals_and_tangents();
};

} // namespace bbake
