#pragma once

#include "bbake/mesh_soa.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace bbake {

struct RayHit {
    bool     hit     = false;
    float    t       = std::numeric_limits<float>::infinity();
    float    u       = 0.0f;
    float    v       = 0.0f;
    uint32_t prim_id = UINT32_MAX;
    uint32_t geom_id = 0;
    Vec3     geo_normal{0.0f, 0.0f, 1.0f};
};

// High-poly spatial acceleration structure built ONCE per Bake Set and reused across all maps.
class HighPolyBVH {
public:
    HighPolyBVH();
    ~HighPolyBVH();

    HighPolyBVH(const HighPolyBVH&) = delete;
    HighPolyBVH& operator=(const HighPolyBVH&) = delete;
    HighPolyBVH(HighPolyBVH&&) noexcept;
    HighPolyBVH& operator=(HighPolyBVH&&) noexcept;

    void build(const MeshSoA& mesh);

    RayHit intersect(const Vec3& origin, const Vec3& dir, float tmin, float tmax) const noexcept;
    bool   occluded(const Vec3& origin, const Vec3& dir, float tmin, float tmax) const noexcept;

    // 8-ray packet intersection (Embree 4 SIMD packet traversal on AVX2/AVX-512)
    void intersect8(const Vec3 origins[8], const Vec3 dirs[8], const float tmin[8], const float tmax[8],
                    RayHit out_hits[8]) const noexcept;

    std::string backend_name() const;
    double last_build_ms() const noexcept { return build_ms_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    double build_ms_ = 0.0;
};

} // namespace bbake
