#include "bbake/bvh.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if BBAKE_HAS_EMBREE
#include <embree4/rtcore.h>
#endif

namespace bbake {

namespace {

struct AABB {
    Vec3 mn{ 1e30f,  1e30f,  1e30f};
    Vec3 mx{-1e30f, -1e30f, -1e30f};

    void expand(const Vec3& p) noexcept {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }
    void expand(const AABB& b) noexcept {
        expand(b.mn);
        expand(b.mx);
    }
    float area() const noexcept {
        const float dx = std::max(0.0f, mx.x - mn.x);
        const float dy = std::max(0.0f, mx.y - mn.y);
        const float dz = std::max(0.0f, mx.z - mn.z);
        return 2.0f * (dx * dy + dy * dz + dz * dx);
    }
    bool intersect(const Vec3& o, const Vec3& inv_d, float tmin, float tmax) const noexcept {
        const float tx1 = (mn.x - o.x) * inv_d.x;
        const float tx2 = (mx.x - o.x) * inv_d.x;
        tmin = std::max(tmin, std::min(tx1, tx2));
        tmax = std::min(tmax, std::max(tx1, tx2));

        const float ty1 = (mn.y - o.y) * inv_d.y;
        const float ty2 = (mx.y - o.y) * inv_d.y;
        tmin = std::max(tmin, std::min(ty1, ty2));
        tmax = std::min(tmax, std::max(ty1, ty2));

        const float tz1 = (mn.z - o.z) * inv_d.z;
        const float tz2 = (mx.z - o.z) * inv_d.z;
        tmin = std::max(tmin, std::min(tz1, tz2));
        tmax = std::min(tmax, std::max(tz1, tz2));

        return tmax >= tmin;
    }
};

struct TriData {
    Vec3 p0, e1, e2, n;
    uint32_t prim_id;
};

struct BVHNode {
    AABB box;
    uint32_t left_first = 0;
    uint32_t count      = 0;
};

// Portable SAH-built BVH fallback (used if Embree 4 is disabled at build time).
class FallbackSAHBVH {
public:
    void build(const MeshSoA& mesh) {
        const std::size_t ntris = mesh.num_triangles();
        tris_.resize(ntris);
        indices_.resize(ntris);
        std::vector<Vec3> centroids(ntris);
        std::vector<AABB> boxes(ntris);

        for (std::size_t t = 0; t < ntris; ++t) {
            const uint32_t i0 = mesh.indices[t * 3 + 0];
            const uint32_t i1 = mesh.indices[t * 3 + 1];
            const uint32_t i2 = mesh.indices[t * 3 + 2];
            const Vec3 p0 = mesh.vertex_pos(i0);
            const Vec3 p1 = mesh.vertex_pos(i1);
            const Vec3 p2 = mesh.vertex_pos(i2);
            const Vec3 e1 = p1 - p0;
            const Vec3 e2 = p2 - p0;
            tris_[t] = {p0, e1, e2, normalize_safe(cross(e1, e2)), static_cast<uint32_t>(t)};
            indices_[t] = static_cast<uint32_t>(t);
            boxes[t].expand(p0);
            boxes[t].expand(p1);
            boxes[t].expand(p2);
            centroids[t] = (p0 + p1 + p2) * (1.0f / 3.0f);
        }

        nodes_.clear();
        nodes_.reserve(ntris * 2);
        if (ntris == 0) return;
        nodes_.emplace_back();
        build_recursive(0, 0, static_cast<uint32_t>(ntris), centroids, boxes);
    }

    RayHit intersect(const Vec3& o, const Vec3& d, float tmin, float tmax) const noexcept {
        RayHit best;
        best.t = tmax;
        if (nodes_.empty()) return best;

        const Vec3 inv_d{
            std::fabs(d.x) > 1e-12f ? 1.0f / d.x : std::copysign(1e12f, d.x),
            std::fabs(d.y) > 1e-12f ? 1.0f / d.y : std::copysign(1e12f, d.y),
            std::fabs(d.z) > 1e-12f ? 1.0f / d.z : std::copysign(1e12f, d.z)
        };

        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const BVHNode& node = nodes_[stack[--sp]];
            if (!node.box.intersect(o, inv_d, tmin, best.t)) continue;
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const TriData& tr = tris_[indices_[node.left_first + i]];
                    const Vec3 h = cross(d, tr.e2);
                    const float a = dot(tr.e1, h);
                    if (std::fabs(a) < 1e-10f) continue;
                    const float f = 1.0f / a;
                    const Vec3 s = o - tr.p0;
                    const float u = f * dot(s, h);
                    if (u < 0.0f || u > 1.0f) continue;
                    const Vec3 q = cross(s, tr.e1);
                    const float v = f * dot(d, q);
                    if (v < 0.0f || u + v > 1.0f) continue;
                    const float t = f * dot(tr.e2, q);
                    if (t >= tmin && t < best.t) {
                        best.hit = true;
                        best.t = t;
                        best.u = u;
                        best.v = v;
                        best.prim_id = tr.prim_id;
                        best.geo_normal = tr.n;
                    }
                }
            } else {
                stack[sp++] = node.left_first;
                stack[sp++] = node.left_first + 1;
            }
        }
        return best;
    }

    bool occluded(const Vec3& o, const Vec3& d, float tmin, float tmax) const noexcept {
        return intersect(o, d, tmin, tmax).hit;
    }

private:
    void build_recursive(uint32_t node_idx, uint32_t start, uint32_t count,
                         const std::vector<Vec3>& centroids, const std::vector<AABB>& boxes) {
        AABB bounds;
        AABB cbounds;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t tid = indices_[start + i];
            bounds.expand(boxes[tid]);
            cbounds.expand(centroids[tid]);
        }
        nodes_[node_idx].box = bounds;
        if (count <= 4) {
            nodes_[node_idx].left_first = start;
            nodes_[node_idx].count = count;
            return;
        }

        const float dx = cbounds.mx.x - cbounds.mn.x;
        const float dy = cbounds.mx.y - cbounds.mn.y;
        const float dz = cbounds.mx.z - cbounds.mn.z;
        int axis = 0;
        if (dy > dx && dy > dz) axis = 1;
        else if (dz > dx && dz > dy) axis = 2;

        const float mid_val = axis == 0 ? 0.5f * (cbounds.mn.x + cbounds.mx.x)
                            : axis == 1 ? 0.5f * (cbounds.mn.y + cbounds.mx.y)
                                        : 0.5f * (cbounds.mn.z + cbounds.mx.z);

        auto get_c = [&](uint32_t tid) {
            return axis == 0 ? centroids[tid].x : (axis == 1 ? centroids[tid].y : centroids[tid].z);
        };

        uint32_t mid = start;
        for (uint32_t i = start; i < start + count; ++i) {
            if (get_c(indices_[i]) < mid_val) {
                std::swap(indices_[i], indices_[mid++]);
            }
        }
        if (mid == start || mid == start + count) {
            mid = start + count / 2;
        }

        const uint32_t left_idx = static_cast<uint32_t>(nodes_.size());
        nodes_.emplace_back();
        nodes_.emplace_back();
        nodes_[node_idx].left_first = left_idx;
        nodes_[node_idx].count = 0;

        build_recursive(left_idx, start, mid - start, centroids, boxes);
        build_recursive(left_idx + 1, mid, start + count - mid, centroids, boxes);
    }

    std::vector<TriData> tris_;
    std::vector<uint32_t> indices_;
    std::vector<BVHNode> nodes_;
};

} // namespace

struct HighPolyBVH::Impl {
#if BBAKE_HAS_EMBREE
    RTCDevice device = nullptr;
    RTCScene  scene  = nullptr;

    ~Impl() {
        if (scene) rtcReleaseScene(scene);
        if (device) rtcReleaseDevice(device);
    }
#endif
    FallbackSAHBVH fallback;
    bool using_embree = false;
};

HighPolyBVH::HighPolyBVH() : impl_(std::make_unique<Impl>()) {}
HighPolyBVH::~HighPolyBVH() = default;
HighPolyBVH::HighPolyBVH(HighPolyBVH&&) noexcept = default;
HighPolyBVH& HighPolyBVH::operator=(HighPolyBVH&&) noexcept = default;

void HighPolyBVH::build(const MeshSoA& mesh) {
    const auto t0 = std::chrono::steady_clock::now();

    const std::size_t nverts = mesh.num_vertices();
    const std::size_t ntris  = mesh.num_triangles();

#if BBAKE_HAS_EMBREE
    if (impl_->scene) { rtcReleaseScene(impl_->scene); impl_->scene = nullptr; }
    if (!impl_->device) {
        impl_->device = rtcNewDevice(nullptr);
    }
    if (impl_->device && nverts > 0 && ntris > 0) {
        impl_->scene = rtcNewScene(impl_->device);
        rtcSetSceneBuildQuality(impl_->scene, RTC_BUILD_QUALITY_HIGH);
        rtcSetSceneFlags(impl_->scene, RTC_SCENE_FLAG_ROBUST);

        RTCGeometry geom = rtcNewGeometry(impl_->device, RTC_GEOMETRY_TYPE_TRIANGLE);
        // Embree requires AoS float3 vertex buffer with 16-byte padding at end.
        float* vb = static_cast<float*>(rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(float) * 3, nverts));
        for (std::size_t i = 0; i < nverts; ++i) {
            vb[i * 3 + 0] = mesh.px[i];
            vb[i * 3 + 1] = mesh.py[i];
            vb[i * 3 + 2] = mesh.pz[i];
        }

        uint32_t* ib = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, sizeof(uint32_t) * 3, ntris));
        std::memcpy(ib, mesh.indices.data(), ntris * 3 * sizeof(uint32_t));

        rtcCommitGeometry(geom);
        rtcAttachGeometry(impl_->scene, geom);
        rtcReleaseGeometry(geom);
        rtcCommitScene(impl_->scene);
        impl_->using_embree = true;
    } else {
        impl_->fallback.build(mesh);
        impl_->using_embree = false;
    }
#else
    impl_->fallback.build(mesh);
    impl_->using_embree = false;
#endif

    const auto t1 = std::chrono::steady_clock::now();
    build_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

RayHit HighPolyBVH::intersect(const Vec3& origin, const Vec3& dir, float tmin, float tmax) const noexcept {
#if BBAKE_HAS_EMBREE
    if (impl_->using_embree && impl_->scene) {
        RTCRayHit rh{};
        rh.ray.org_x = origin.x;
        rh.ray.org_y = origin.y;
        rh.ray.org_z = origin.z;
        rh.ray.dir_x = dir.x;
        rh.ray.dir_y = dir.y;
        rh.ray.dir_z = dir.z;
        rh.ray.tnear = tmin;
        rh.ray.tfar  = tmax;
        rh.ray.mask  = 0xFFFFFFFFu;
        rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rh.hit.primID = RTC_INVALID_GEOMETRY_ID;

        rtcIntersect1(impl_->scene, &rh);

        RayHit out;
        if (rh.hit.geomID != RTC_INVALID_GEOMETRY_ID) {
            out.hit = true;
            out.t = rh.ray.tfar;
            out.u = rh.hit.u;
            out.v = rh.hit.v;
            out.prim_id = rh.hit.primID;
            out.geom_id = rh.hit.geomID;
            out.geo_normal = normalize_safe({rh.hit.Ng_x, rh.hit.Ng_y, rh.hit.Ng_z});
        }
        return out;
    }
#endif
    return impl_->fallback.intersect(origin, dir, tmin, tmax);
}

bool HighPolyBVH::occluded(const Vec3& origin, const Vec3& dir, float tmin, float tmax) const noexcept {
#if BBAKE_HAS_EMBREE
    if (impl_->using_embree && impl_->scene) {
        RTCRay ray{};
        ray.org_x = origin.x;
        ray.org_y = origin.y;
        ray.org_z = origin.z;
        ray.dir_x = dir.x;
        ray.dir_y = dir.y;
        ray.dir_z = dir.z;
        ray.tnear = tmin;
        ray.tfar  = tmax;
        ray.mask  = 0xFFFFFFFFu;
        rtcOccluded1(impl_->scene, &ray);
        return ray.tfar < 0.0f;
    }
#endif
    return impl_->fallback.occluded(origin, dir, tmin, tmax);
}

void HighPolyBVH::intersect8(const Vec3 origins[8], const Vec3 dirs[8], const float tmin[8], const float tmax[8],
                             RayHit out_hits[8]) const noexcept {
#if BBAKE_HAS_EMBREE
    if (impl_->using_embree && impl_->scene) {
        alignas(32) int valid[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        alignas(32) RTCRayHit8 rh{};
        for (int i = 0; i < 8; ++i) {
            rh.ray.org_x[i] = origins[i].x;
            rh.ray.org_y[i] = origins[i].y;
            rh.ray.org_z[i] = origins[i].z;
            rh.ray.dir_x[i] = dirs[i].x;
            rh.ray.dir_y[i] = dirs[i].y;
            rh.ray.dir_z[i] = dirs[i].z;
            rh.ray.tnear[i] = tmin[i];
            rh.ray.tfar[i]  = tmax[i];
            rh.ray.mask[i]  = 0xFFFFFFFFu;
            rh.hit.geomID[i] = RTC_INVALID_GEOMETRY_ID;
            rh.hit.primID[i] = RTC_INVALID_GEOMETRY_ID;
        }
        rtcIntersect8(valid, impl_->scene, &rh);
        for (int i = 0; i < 8; ++i) {
            RayHit out;
            if (rh.hit.geomID[i] != RTC_INVALID_GEOMETRY_ID) {
                out.hit = true;
                out.t = rh.ray.tfar[i];
                out.u = rh.hit.u[i];
                out.v = rh.hit.v[i];
                out.prim_id = rh.hit.primID[i];
                out.geom_id = rh.hit.geomID[i];
                out.geo_normal = normalize_safe({rh.hit.Ng_x[i], rh.hit.Ng_y[i], rh.hit.Ng_z[i]});
            }
            out_hits[i] = out;
        }
        return;
    }
#endif
    for (int i = 0; i < 8; ++i) {
        out_hits[i] = intersect(origins[i], dirs[i], tmin[i], tmax[i]);
    }
}

std::string HighPolyBVH::backend_name() const {
#if BBAKE_HAS_EMBREE
    if (impl_->using_embree) return "Intel Embree 4";
#endif
    return "Fallback SAH BVH";
}

} // namespace bbake
