#include "bbake/baker.hpp"
#include "bbake/arena.hpp"
#include "bbake/cage.hpp"
#include "bbake/gpu_backend.hpp"
#include "bbake/image_io.hpp"
#include "bbake/jfa.hpp"
#include "bbake/morton.hpp"
#include "bbake/postprocess.hpp"
#include "bbake/sampling.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <sstream>
#include <vector>

#if BBAKE_HAS_TBB
#include <tbb/enumerable_thread_specific.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#endif

namespace bbake {

namespace {

struct UVTriBin {
    uint32_t tri_idx;
    float u0, v0, u1, v1, u2, v2;
    float inv_denom;
    float min_u, min_v, max_u, max_v;
};

struct TileTriGrid {
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t tile_size = 64;
    std::vector<UVTriBin> tris;
    std::vector<std::vector<uint32_t>> bins;
};

TileTriGrid build_uv_tile_grid(const MeshSoA& lowpoly,
                               uint32_t width,
                               uint32_t height,
                               uint32_t tile_size,
                               float u_off,
                               float v_off) {
    TileTriGrid grid;
    grid.tile_size = std::max<uint32_t>(8u, tile_size);
    grid.tiles_x = (width + grid.tile_size - 1u) / grid.tile_size;
    grid.tiles_y = (height + grid.tile_size - 1u) / grid.tile_size;
    grid.bins.resize(static_cast<std::size_t>(grid.tiles_x) * grid.tiles_y);

    const std::size_t ntris = lowpoly.num_triangles();
    grid.tris.reserve(ntris);

    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);

    for (std::size_t t = 0; t < ntris; ++t) {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f, u2 = 0.0f, v2 = 0.0f;
        if (!lowpoly.u.empty()) {
            if (lowpoly.corner_uvs) {
                const std::size_t b = t * 3;
                u0 = lowpoly.u[b + 0]; v0 = lowpoly.v[b + 0];
                u1 = lowpoly.u[b + 1]; v1 = lowpoly.v[b + 1];
                u2 = lowpoly.u[b + 2]; v2 = lowpoly.v[b + 2];
            } else {
                const uint32_t i0 = lowpoly.indices[t * 3 + 0];
                const uint32_t i1 = lowpoly.indices[t * 3 + 1];
                const uint32_t i2 = lowpoly.indices[t * 3 + 2];
                u0 = lowpoly.u[i0]; v0 = lowpoly.v[i0];
                u1 = lowpoly.u[i1]; v1 = lowpoly.v[i1];
                u2 = lowpoly.u[i2]; v2 = lowpoly.v[i2];
            }
        }

        // Shift into local [0, 1] UV space for the active UDIM tile
        u0 -= u_off; u1 -= u_off; u2 -= u_off;
        v0 -= v_off; v1 -= v_off; v2 -= v_off;

        const float denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if (std::fabs(denom) < 1e-12f) continue;

        const float min_u = std::min({u0, u1, u2});
        const float max_u = std::max({u0, u1, u2});
        const float min_v = std::min({v0, v1, v2});
        const float max_v = std::max({v0, v1, v2});

        // Skip triangles outside [0, 1] UV range for this tile
        if (max_u < 0.0f || min_u > 1.0f || max_v < 0.0f || min_v > 1.0f) continue;

        const uint32_t bin_tri_id = static_cast<uint32_t>(grid.tris.size());
        grid.tris.push_back(UVTriBin{
            .tri_idx = static_cast<uint32_t>(t),
            .u0 = u0, .v0 = v0, .u1 = u1, .v1 = v1, .u2 = u2, .v2 = v2,
            .inv_denom = 1.0f / denom,
            .min_u = min_u, .min_v = min_v, .max_u = max_u, .max_v = max_v
        });

        const int32_t px0 = std::clamp(static_cast<int32_t>(std::floor(min_u * fw)) - 1, 0, static_cast<int32_t>(width) - 1);
        const int32_t px1 = std::clamp(static_cast<int32_t>(std::ceil(max_u * fw)) + 1,  0, static_cast<int32_t>(width) - 1);
        const int32_t py0 = std::clamp(static_cast<int32_t>(std::floor(min_v * fh)) - 1, 0, static_cast<int32_t>(height) - 1);
        const int32_t py1 = std::clamp(static_cast<int32_t>(std::ceil(max_v * fh)) + 1,  0, static_cast<int32_t>(height) - 1);

        const uint32_t tx0 = static_cast<uint32_t>(px0) / grid.tile_size;
        const uint32_t tx1 = static_cast<uint32_t>(px1) / grid.tile_size;
        const uint32_t ty0 = static_cast<uint32_t>(py0) / grid.tile_size;
        const uint32_t ty1 = static_cast<uint32_t>(py1) / grid.tile_size;

        for (uint32_t ty = ty0; ty <= ty1; ++ty) {
            for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                grid.bins[static_cast<std::size_t>(ty) * grid.tiles_x + tx].push_back(bin_tri_id);
            }
        }
    }

    return grid;
}

inline bool barycentric_uv(const UVTriBin& tb, float u, float v, float& w0, float& w1, float& w2) noexcept {
    constexpr float eps = -1e-4f;
    w0 = ((tb.v1 - tb.v2) * (u - tb.u2) + (tb.u2 - tb.u1) * (v - tb.v2)) * tb.inv_denom;
    w1 = ((tb.v2 - tb.v0) * (u - tb.u2) + (tb.u0 - tb.u2) * (v - tb.v2)) * tb.inv_denom;
    w2 = 1.0f - w0 - w1;
    return w0 >= eps && w1 >= eps && w2 >= eps;
}

inline Vec3 to_tangent_space(const Vec3& world_n, const Vec3& lp_n, const Vec3& lp_t, float tsign) noexcept {
    Vec3 t = normalize_safe(lp_t - lp_n * dot(lp_n, lp_t), {1.0f, 0.0f, 0.0f});
    Vec3 b = normalize_safe(cross(lp_n, t) * tsign, {0.0f, 1.0f, 0.0f});
    Vec3 ts{dot(world_n, t), dot(world_n, b), dot(world_n, lp_n)};
    return normalize_safe(ts, {0.0f, 0.0f, 1.0f});
}

inline std::string make_ext(ImageFormat fmt) {
    switch (fmt) {
        case ImageFormat::PNG8:
        case ImageFormat::PNG16:  return ".png";
        case ImageFormat::EXR16F:
        case ImageFormat::EXR32F: return ".exr";
        case ImageFormat::TGA8:   return ".tga";
    }
    return ".exr";
}

} // namespace

BakeEngine::BakeEngine() = default;
BakeEngine::~BakeEngine() = default;

BuildInfo BakeEngine::build_info() noexcept {
    return BuildInfo{};
}

std::string BakeEngine::capabilities_summary() {
    GpuBakeBackend gpu;
    const auto ginfo = gpu.probe();
    std::ostringstream oss;
    oss << "Bbake C++26 Engine | ";
    oss << (BBAKE_HAS_EMBREE ? "Embree4" : "SAH-BVH") << " | ";
    oss << "SIMD:" << simd::active_target_name() << " | ";
    oss << (BBAKE_HAS_TBB ? "oneTBB" : "Serial") << " | ";
    oss << (BBAKE_HAS_MIMALLOC ? "mimalloc" : "stdalloc") << " | ";
    oss << "IO:" << (BBAKE_HAS_SPNG ? "spng" : (BBAKE_HAS_PNG ? "libpng" : "tga"))
        << (BBAKE_HAS_OPENEXR ? "+OpenEXR" : "") << " | ";
    oss << "GPU:" << (ginfo.available ? ginfo.name : "None (CPU fallback)");
    return oss.str();
}

BakeOutput BakeEngine::bake_set(const MeshSoA& highpoly_in,
                                const MeshSoA& lowpoly_in,
                                const BakeSettings& settings,
                                ProgressState& progress) {
    const auto t_start = std::chrono::steady_clock::now();
    progress.reset();

    BakeOutput out;
    out.simd_target = simd::active_target_name();

    if (lowpoly_in.num_triangles() == 0 || highpoly_in.num_triangles() == 0) {
        progress.error_message = "Empty high-poly or low-poly mesh";
        progress.finished.store(true, std::memory_order_release);
        return out;
    }

    // Optional GPU probe & automatic fallback
    if (settings.backend == BackendKind::GPU_Vulkan || settings.backend == BackendKind::Auto) {
        GpuBakeBackend gpu;
        if (settings.backend == BackendKind::GPU_Vulkan) {
            if (gpu.execute_bake(highpoly_in, lowpoly_in, settings, progress, out)) {
                return out;
            }
        }
    }

    // Prepare mutable copies only if normals/tangents need generation
    MeshSoA highpoly = highpoly_in;
    MeshSoA lowpoly  = lowpoly_in;
    highpoly.ensure_normals_and_tangents();
    lowpoly.ensure_normals_and_tangents();

    const uint32_t out_W = settings.width;
    const uint32_t out_H = settings.height;
    const uint32_t aa = (settings.aa_factor == 4u) ? 4u : ((settings.aa_factor == 2u) ? 2u : 1u);
    const uint32_t W = out_W * aa;
    const uint32_t H = out_H * aa;
    const MapType maps = static_cast<MapType>(settings.map_mask);

    const bool want_nts    = has_map(maps, MapType::NormalTS);
    const bool want_nws    = has_map(maps, MapType::NormalWS);
    const bool want_ao     = has_map(maps, MapType::AO);
    const bool want_bent   = has_map(maps, MapType::BentNormal);
    const bool want_curv   = has_map(maps, MapType::Curvature);
    const bool want_thick  = has_map(maps, MapType::Thickness);
    const bool want_h      = has_map(maps, MapType::Height);
    const bool want_id     = has_map(maps, MapType::MaterialID);
    const bool want_vcol   = has_map(maps, MapType::VertexColor);
    const bool want_uvt    = has_map(maps, MapType::UVTransfer);
    const bool want_pos    = has_map(maps, MapType::Position);
    const bool want_cavity = has_map(maps, MapType::Cavity);
    const bool want_edge   = has_map(maps, MapType::EdgeMask);

    // High-poly world bounding box for normalized Position map
    Vec3 hp_min{1e30f, 1e30f, 1e30f};
    Vec3 hp_max{-1e30f, -1e30f, -1e30f};
    if (want_pos) {
        const std::size_t nv = highpoly.num_vertices();
        for (std::size_t i = 0; i < nv; ++i) {
            hp_min.x = std::min(hp_min.x, highpoly.px[i]);
            hp_min.y = std::min(hp_min.y, highpoly.py[i]);
            hp_min.z = std::min(hp_min.z, highpoly.pz[i]);
            hp_max.x = std::max(hp_max.x, highpoly.px[i]);
            hp_max.y = std::max(hp_max.y, highpoly.py[i]);
            hp_max.z = std::max(hp_max.z, highpoly.pz[i]);
        }
    }
    const Vec3 hp_inv_ext{
        1.0f / std::max(hp_max.x - hp_min.x, 1e-6f),
        1.0f / std::max(hp_max.y - hp_min.y, 1e-6f),
        1.0f / std::max(hp_max.z - hp_min.z, 1e-6f)
    };

    if (want_nts)    out.normal_ts.allocate(W, H, 4, 0.0f);
    if (want_nws)    out.normal_ws.allocate(W, H, 4, 0.0f);
    if (want_ao)     out.ao.allocate(W, H, 4, 0.0f);
    if (want_bent)   out.bent_normal.allocate(W, H, 4, 0.0f);
    if (want_curv)   out.curvature.allocate(W, H, 4, 0.0f);
    if (want_thick)  out.thickness.allocate(W, H, 4, 0.0f);
    if (want_h)      out.height.allocate(W, H, 4, 0.0f);
    if (want_id)     out.material_id.allocate(W, H, 4, 0.0f);
    if (want_vcol)   out.vertex_color.allocate(W, H, 4, 0.0f);
    if (want_uvt)    out.uv_transfer.allocate(W, H, 4, 0.0f);
    if (want_pos)    out.position.allocate(W, H, 4, 0.0f);
    if (want_cavity) out.cavity.allocate(W, H, 4, 0.0f);
    if (want_edge)   out.edge_mask.allocate(W, H, 4, 0.0f);
    out.coverage_mask.assign(static_cast<std::size_t>(W) * H, 0);

    // Pre-fill flat normal defaults for empty gutters
    if (want_nts) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(W) * H; ++i) {
            out.normal_ts.data[i * 4 + 0] = 0.5f;
            out.normal_ts.data[i * 4 + 1] = 0.5f;
            out.normal_ts.data[i * 4 + 2] = 1.0f;
            out.normal_ts.data[i * 4 + 3] = 1.0f;
        }
    }

    // Step 1: Build high-poly BVH ONCE per bake set
    progress.stage_name = "Building Embree 4 BVH";
    HighPolyBVH bvh;
    bvh.build(highpoly);
    out.bvh_build_ms = bvh.last_build_ms();
    out.backend_name = bvh.backend_name();
    progress.backend_used = out.backend_name;
    progress.bvh_build_ms.store(out.bvh_build_ms, std::memory_order_relaxed);

    // Step 2: Build smooth/hard cage displacement
    const CageGeometry cage = build_cage(lowpoly, settings.cage_offset, settings.cage_mode);

    // Step 3: Compute UDIM offset, bin low-poly UV triangles & generate Morton Z-order tiles
    const uint32_t tile_idx = (settings.udim_tile >= 1001u) ? (settings.udim_tile - 1001u) : 0u;
    const float u_off = static_cast<float>(tile_idx % 10u);
    const float v_off = static_cast<float>(tile_idx / 10u);

    const auto tiles = build_morton_tiles(W, H, settings.tile_size);
    const TileTriGrid grid = build_uv_tile_grid(lowpoly, W, H, settings.tile_size, u_off, v_off);
    progress.total_tiles.store(static_cast<uint32_t>(tiles.size()), std::memory_order_relaxed);
    progress.stage_name = (aa > 1) ? "Fused Multi-Map Bake (SSAA)" : "Fused Multi-Map Bake";

    const auto t_bake0 = std::chrono::steady_clock::now();
    std::atomic<uint64_t> ray_counter{0};

    const float inv_w = 1.0f / static_cast<float>(W);
    const float inv_h = 1.0f / static_cast<float>(H);
    const float max_dist = std::max(settings.max_ray_distance + std::fabs(settings.cage_offset), 1e-4f);
    const float h_range = std::max(settings.height_max - settings.height_min, 1e-6f);
    const uint32_t base_samples = std::max<uint32_t>(1u, settings.samples);
    const uint32_t max_samples = settings.use_adaptive
        ? std::max(base_samples, settings.max_adaptive_samples)
        : base_samples;

    // Tile kernel — executes zero heap allocations via per-thread arena!
    auto process_tile = [&](const BakeTile& tile, ThreadArena& arena) {
        if (progress.cancelled.load(std::memory_order_relaxed)) return;
        arena.reset();

        const uint32_t tx = tile.x0 / grid.tile_size;
        const uint32_t ty = tile.y0 / grid.tile_size;
        const auto& tri_list = grid.bins[static_cast<std::size_t>(ty) * grid.tiles_x + tx];
        if (tri_list.empty()) {
            progress.completed_tiles.fetch_add(1u, std::memory_order_relaxed);
            return;
        }

        uint64_t local_rays = 0;

        // Pre-allocate scratch buffers from thread-local arena (zero malloc!)
        Vec3* ao_dirs = (want_ao || want_bent || want_curv)
            ? arena.alloc_array<Vec3>(max_samples)
            : nullptr;
        (void)ao_dirs;

        for (uint32_t py = tile.y0; py < tile.y0 + tile.h; ++py) {
            const float uv_y = (static_cast<float>(py) + 0.5f) * inv_h;
            for (uint32_t px = tile.x0; px < tile.x0 + tile.w; ++px) {
                const float uv_x = (static_cast<float>(px) + 0.5f) * inv_w;

                // Find covering low-poly UV triangle
                const UVTriBin* hit_tb = nullptr;
                float bw0 = 0.0f, bw1 = 0.0f, bw2 = 0.0f;
                for (uint32_t bidx : tri_list) {
                    const UVTriBin& tb = grid.tris[bidx];
                    if (uv_x < tb.min_u - 1e-4f || uv_x > tb.max_u + 1e-4f ||
                        uv_y < tb.min_v - 1e-4f || uv_y > tb.max_v + 1e-4f) {
                        continue;
                    }
                    if (barycentric_uv(tb, uv_x, uv_y, bw0, bw1, bw2)) {
                        hit_tb = &tb;
                        break;
                    }
                }
                if (!hit_tb) continue;

                const uint32_t ltri = hit_tb->tri_idx;
                const uint32_t i0 = lowpoly.indices[ltri * 3 + 0];
                const uint32_t i1 = lowpoly.indices[ltri * 3 + 1];
                const uint32_t i2 = lowpoly.indices[ltri * 3 + 2];

                // Interpolate low-poly surface position, normal, tangent, and cage origin
                const Vec3 lp_pos = lowpoly.vertex_pos(i0) * bw0 +
                                    lowpoly.vertex_pos(i1) * bw1 +
                                    lowpoly.vertex_pos(i2) * bw2;
                const Vec3 lp_n = normalize_safe(
                    lowpoly.vertex_normal(i0) * bw0 +
                    lowpoly.vertex_normal(i1) * bw1 +
                    lowpoly.vertex_normal(i2) * bw2
                );
                const Vec3 lp_t = normalize_safe(
                    Vec3{lowpoly.tx[i0], lowpoly.ty[i0], lowpoly.tz[i0]} * bw0 +
                    Vec3{lowpoly.tx[i1], lowpoly.ty[i1], lowpoly.tz[i1]} * bw1 +
                    Vec3{lowpoly.tx[i2], lowpoly.ty[i2], lowpoly.tz[i2]} * bw2,
                    {1.0f, 0.0f, 0.0f}
                );
                const float tsign = (lowpoly.tsign[i0] * bw0 + lowpoly.tsign[i1] * bw1 + lowpoly.tsign[i2] * bw2) >= 0.0f ? 1.0f : -1.0f;

                const Vec3 cage_pos{
                    cage.px[i0] * bw0 + cage.px[i1] * bw1 + cage.px[i2] * bw2,
                    cage.py[i0] * bw0 + cage.py[i1] * bw1 + cage.py[i2] * bw2,
                    cage.pz[i0] * bw0 + cage.pz[i1] * bw1 + cage.pz[i2] * bw2
                };
                const Vec3 ray_dir = normalize_safe(
                    Vec3{-cage.nx[i0], -cage.ny[i0], -cage.nz[i0]} * bw0 +
                    Vec3{-cage.nx[i1], -cage.ny[i1], -cage.nz[i1]} * bw1 +
                    Vec3{-cage.nx[i2], -cage.ny[i2], -cage.nz[i2]} * bw2,
                    -lp_n
                );

                // SINGLE-PASS PRIMARY RAY: cast once, extract NormalTS, NormalWS, Height, MatID, VCol, UVTransfer simultaneously!
                const RayHit primary = bvh.intersect(cage_pos, ray_dir, settings.ray_bias, max_dist);
                ++local_rays;
                if (!primary.hit) continue;

                const std::size_t pidx = static_cast<std::size_t>(py) * W + px;
                const std::size_t o4 = pidx * 4;
                out.coverage_mask[pidx] = 1;

                const Vec3 hp_pos = cage_pos + ray_dir * primary.t;
                const Vec3 hp_n = highpoly.interp_normal(primary.prim_id, primary.u, primary.v);

                if (want_nws) {
                    out.normal_ws.data[o4 + 0] = hp_n.x * 0.5f + 0.5f;
                    out.normal_ws.data[o4 + 1] = hp_n.y * 0.5f + 0.5f;
                    out.normal_ws.data[o4 + 2] = hp_n.z * 0.5f + 0.5f;
                    out.normal_ws.data[o4 + 3] = 1.0f;
                }

                if (want_nts) {
                    const Vec3 ts = to_tangent_space(hp_n, lp_n, lp_t, tsign);
                    out.normal_ts.data[o4 + 0] = ts.x * 0.5f + 0.5f;
                    out.normal_ts.data[o4 + 1] = ts.y * 0.5f + 0.5f;
                    out.normal_ts.data[o4 + 2] = ts.z * 0.5f + 0.5f;
                    out.normal_ts.data[o4 + 3] = 1.0f;
                }

                if (want_h) {
                    const float signed_h = dot(hp_pos - lp_pos, lp_n);
                    const float val = settings.height_normalize
                        ? std::clamp((signed_h - settings.height_min) / h_range, 0.0f, 1.0f)
                        : signed_h;
                    out.height.data[o4 + 0] = val;
                    out.height.data[o4 + 1] = val;
                    out.height.data[o4 + 2] = val;
                    out.height.data[o4 + 3] = 1.0f;
                }

                if (want_id) {
                    const uint32_t mid = (primary.prim_id < highpoly.material_ids.size())
                        ? highpoly.material_ids[primary.prim_id]
                        : 0u;
                    float rgb[3];
                    material_id_to_rgb(mid, rgb);
                    out.material_id.data[o4 + 0] = rgb[0];
                    out.material_id.data[o4 + 1] = rgb[1];
                    out.material_id.data[o4 + 2] = rgb[2];
                    out.material_id.data[o4 + 3] = 1.0f;
                }

                if (want_vcol) {
                    float rgba[4];
                    highpoly.interp_vcol(primary.prim_id, primary.u, primary.v, rgba);
                    out.vertex_color.data[o4 + 0] = rgba[0];
                    out.vertex_color.data[o4 + 1] = rgba[1];
                    out.vertex_color.data[o4 + 2] = rgba[2];
                    out.vertex_color.data[o4 + 3] = rgba[3];
                }

                if (want_uvt) {
                    float hu = 0.0f, hv = 0.0f;
                    highpoly.interp_uv(primary.prim_id, primary.u, primary.v, hu, hv);
                    out.uv_transfer.data[o4 + 0] = hu;
                    out.uv_transfer.data[o4 + 1] = hv;
                    out.uv_transfer.data[o4 + 2] = 0.0f;
                    out.uv_transfer.data[o4 + 3] = 1.0f;
                }

                // Secondary Hemisphere Pass: AO + Bent Normal (with Adaptive Variance Supersampling!)
                if (want_ao || want_bent) {
                    const Vec3 ao_org = hp_pos + hp_n * (settings.ray_bias * 4.0f);
                    float occ_sum = 0.0f;
                    Vec3 bent{0.0f, 0.0f, 0.0f};
                    uint32_t taken = 0;

                    for (uint32_t s = 0; s < max_samples; ++s) {
                        float r1 = 0.0f, r2 = 0.0f;
                        sample_2d(settings.pattern, s, px, py, r1, r2);
                        const Vec3 d = cosine_sample_hemisphere(r1, r2, hp_n);
                        const bool hit = bvh.occluded(ao_org, d, settings.ray_bias, settings.ao_distance);
                        ++local_rays;
                        if (hit) {
                            occ_sum += 1.0f;
                        } else {
                            bent += d;
                        }
                        ++taken;

                        // Adaptive stop on low-variance flat regions after base_samples
                        if (settings.use_adaptive && taken >= base_samples && (taken % 8u == 0u)) {
                            const float mean = occ_sum / static_cast<float>(taken);
                            const float var = mean * (1.0f - mean) / static_cast<float>(taken);
                            if (std::sqrt(var) < settings.adaptive_threshold) break;
                        }
                    }

                    const float ao_val = 1.0f - (occ_sum / static_cast<float>(std::max<uint32_t>(1u, taken)));
                    if (want_ao) {
                        out.ao.data[o4 + 0] = ao_val;
                        out.ao.data[o4 + 1] = ao_val;
                        out.ao.data[o4 + 2] = ao_val;
                        out.ao.data[o4 + 3] = 1.0f;
                    }
                    if (want_bent) {
                        const Vec3 bn = normalize_safe(bent, hp_n);
                        const Vec3 bts = to_tangent_space(bn, lp_n, lp_t, tsign);
                        out.bent_normal.data[o4 + 0] = bts.x * 0.5f + 0.5f;
                        out.bent_normal.data[o4 + 1] = bts.y * 0.5f + 0.5f;
                        out.bent_normal.data[o4 + 2] = bts.z * 0.5f + 0.5f;
                        out.bent_normal.data[o4 + 3] = 1.0f;
                    }
                }

                // Thickness Pass: cast inward hemisphere rays from slightly inside surface
                if (want_thick) {
                    const Vec3 in_n = -hp_n;
                    const Vec3 th_org = hp_pos + in_n * (settings.ray_bias * 4.0f);
                    const uint32_t th_samples = std::max<uint32_t>(4u, base_samples / 2u);
                    float dist_sum = 0.0f;
                    for (uint32_t s = 0; s < th_samples; ++s) {
                        float r1 = 0.0f, r2 = 0.0f;
                        sample_2d(settings.pattern, s + 101u, px, py, r1, r2);
                        const Vec3 d = cosine_sample_hemisphere(r1, r2, in_n);
                        const RayHit th = bvh.intersect(th_org, d, settings.ray_bias, settings.thickness_distance);
                        ++local_rays;
                        dist_sum += th.hit ? (th.t / settings.thickness_distance) : 1.0f;
                    }
                    const float tv = std::clamp(dist_sum / static_cast<float>(th_samples), 0.0f, 1.0f);
                    out.thickness.data[o4 + 0] = tv;
                    out.thickness.data[o4 + 1] = tv;
                    out.thickness.data[o4 + 2] = tv;
                    out.thickness.data[o4 + 3] = 1.0f;
                }

                // Curvature / EdgeMask Pass: estimate convexity/concavity from local neighborhood normal divergence
                if (want_curv || want_edge) {
                    Vec3 t1, t2;
                    build_onb(hp_n, t1, t2);
                    const Vec3 offsets[4] = {t1, -t1, t2, -t2};
                    float curv_sum = 0.0f;
                    int valid_n = 0;
                    for (int k = 0; k < 4; ++k) {
                        const Vec3 probe = hp_pos + offsets[k] * settings.curvature_radius + hp_n * settings.curvature_radius;
                        const RayHit ch = bvh.intersect(probe, -hp_n, 0.0f, settings.curvature_radius * 2.5f);
                        ++local_rays;
                        if (ch.hit) {
                            const Vec3 cn = highpoly.interp_normal(ch.prim_id, ch.u, ch.v);
                            // Positive = convex (ridge), negative = concave (crevice)
                            curv_sum += dot(cn - hp_n, offsets[k]);
                            ++valid_n;
                        }
                    }
                    const float c_raw = (valid_n > 0) ? (curv_sum / static_cast<float>(valid_n)) : 0.0f;
                    if (want_curv) {
                        const float c_val = std::clamp(0.5f + c_raw * settings.curvature_strength, 0.0f, 1.0f);
                        out.curvature.data[o4 + 0] = c_val;
                        out.curvature.data[o4 + 1] = c_val;
                        out.curvature.data[o4 + 2] = c_val;
                        out.curvature.data[o4 + 3] = 1.0f;
                    }
                    if (want_edge) {
                        const float e_val = std::clamp(c_raw * settings.curvature_strength * 2.5f, 0.0f, 1.0f);
                        out.edge_mask.data[o4 + 0] = e_val;
                        out.edge_mask.data[o4 + 1] = e_val;
                        out.edge_mask.data[o4 + 2] = e_val;
                        out.edge_mask.data[o4 + 3] = 1.0f;
                    }
                }

                // Normalized World-Space Bounding Box Position Pass (zero extra rays!)
                if (want_pos) {
                    out.position.data[o4 + 0] = std::clamp((hp_pos.x - hp_min.x) * hp_inv_ext.x, 0.0f, 1.0f);
                    out.position.data[o4 + 1] = std::clamp((hp_pos.y - hp_min.y) * hp_inv_ext.y, 0.0f, 1.0f);
                    out.position.data[o4 + 2] = std::clamp((hp_pos.z - hp_min.z) * hp_inv_ext.z, 0.0f, 1.0f);
                    out.position.data[o4 + 3] = 1.0f;
                }

                // Tight Short-Range Cavity Pass
                if (want_cavity) {
                    const Vec3 cav_org = hp_pos + hp_n * (settings.ray_bias * 4.0f);
                    const uint32_t cav_samples = std::max<uint32_t>(4u, std::min<uint32_t>(base_samples, 16u));
                    float occ_sum = 0.0f;
                    for (uint32_t s = 0; s < cav_samples; ++s) {
                        float r1 = 0.0f, r2 = 0.0f;
                        sample_2d(settings.pattern, s + 211u, px, py, r1, r2);
                        const Vec3 d = cosine_sample_hemisphere(r1, r2, hp_n);
                        if (bvh.occluded(cav_org, d, settings.ray_bias, settings.cavity_distance)) {
                            occ_sum += 1.0f;
                        }
                        ++local_rays;
                    }
                    const float cv = 1.0f - (occ_sum / static_cast<float>(cav_samples));
                    out.cavity.data[o4 + 0] = cv;
                    out.cavity.data[o4 + 1] = cv;
                    out.cavity.data[o4 + 2] = cv;
                    out.cavity.data[o4 + 3] = 1.0f;
                }
            }
        }

        ray_counter.fetch_add(local_rays, std::memory_order_relaxed);
        progress.completed_tiles.fetch_add(1u, std::memory_order_relaxed);
    };

#if BBAKE_HAS_TBB
    tbb::enumerable_thread_specific<ThreadArena> arenas;
    if (settings.num_threads > 0) {
        tbb::global_control gc(tbb::global_control::max_allowed_parallelism, settings.num_threads);
        tbb::parallel_for(std::size_t{0}, tiles.size(), [&](std::size_t i) {
            process_tile(tiles[i], arenas.local());
        });
    } else {
        tbb::parallel_for(std::size_t{0}, tiles.size(), [&](std::size_t i) {
            process_tile(tiles[i], arenas.local());
        });
    }
#else
    ThreadArena arena;
    for (const auto& tile : tiles) {
        process_tile(tile, arena);
    }
#endif

    const auto t_bake1 = std::chrono::steady_clock::now();
    out.bake_ms = std::chrono::duration<double, std::milli>(t_bake1 - t_bake0).count();
    out.total_rays = ray_counter.load(std::memory_order_relaxed);
    out.cancelled = progress.cancelled.load(std::memory_order_relaxed);
    progress.raster_ms.store(out.bake_ms, std::memory_order_relaxed);
    progress.total_rays.store(out.total_rays, std::memory_order_relaxed);

    if (out.cancelled) {
        progress.stage_name = "Cancelled";
        progress.finished.store(true, std::memory_order_release);
        return out;
    }

    // Step 4: Optional SSAA Box Downsample (2x/4x -> target resolution)
    if (aa > 1) {
        progress.stage_name = "Supersampling Downsample";
        auto ds = [&](ImageBuffer& buf) {
            if (!buf.empty()) buf = downsample_box(buf, aa);
        };
        ds(out.normal_ts); ds(out.normal_ws); ds(out.ao); ds(out.bent_normal);
        ds(out.curvature); ds(out.thickness); ds(out.height); ds(out.material_id);
        ds(out.vertex_color); ds(out.uv_transfer); ds(out.position); ds(out.cavity); ds(out.edge_mask);
        out.coverage_mask = downsample_mask(out.coverage_mask, W, H, aa);
    }

    // Step 5: Optional Edge-Preserving Bilateral Denoise inside UV island coverage
    if (settings.denoise_strength > 1e-4f) {
        progress.stage_name = "Bilateral Denoise";
        if (want_ao)     bilateral_denoise(out.ao, out.coverage_mask, settings.denoise_strength);
        if (want_bent)   bilateral_denoise(out.bent_normal, out.coverage_mask, settings.denoise_strength);
        if (want_thick)  bilateral_denoise(out.thickness, out.coverage_mask, settings.denoise_strength);
        if (want_cavity) bilateral_denoise(out.cavity, out.coverage_mask, settings.denoise_strength);
    }

    // Step 6: SIMD Normal Convention Post-Process (OpenGL <-> DirectX)
    if (want_nts && settings.normal_conv == NormalConvention::DirectX) {
        apply_normal_convention(out.normal_ts, NormalConvention::DirectX);
    }

    // Step 7: Jump Flooding Algorithm (JFA) Batch Padding — reuses ONE Voronoi pass for ALL maps!
    const auto t_jfa0 = std::chrono::steady_clock::now();
    if (settings.padding_px > 0) {
        progress.stage_name = "JFA Margin Dilation";
        std::vector<ImageBuffer*> to_dilate;
        if (want_nts)    to_dilate.push_back(&out.normal_ts);
        if (want_nws)    to_dilate.push_back(&out.normal_ws);
        if (want_ao)     to_dilate.push_back(&out.ao);
        if (want_bent)   to_dilate.push_back(&out.bent_normal);
        if (want_curv)   to_dilate.push_back(&out.curvature);
        if (want_thick)  to_dilate.push_back(&out.thickness);
        if (want_h)      to_dilate.push_back(&out.height);
        if (want_id)     to_dilate.push_back(&out.material_id);
        if (want_vcol)   to_dilate.push_back(&out.vertex_color);
        if (want_uvt)    to_dilate.push_back(&out.uv_transfer);
        if (want_pos)    to_dilate.push_back(&out.position);
        if (want_cavity) to_dilate.push_back(&out.cavity);
        if (want_edge)   to_dilate.push_back(&out.edge_mask);
        jfa_dilate_batch(to_dilate, out.coverage_mask, out_W, out_H, settings.padding_px);
    }
    const auto t_jfa1 = std::chrono::steady_clock::now();
    out.jfa_ms = std::chrono::duration<double, std::milli>(t_jfa1 - t_jfa0).count();
    progress.jfa_ms.store(out.jfa_ms, std::memory_order_relaxed);

    // Step 8: Asynchronous Background Image Encoding (libspng / OpenEXR / TGA)
    if (!settings.output_dir.empty()) {
        progress.stage_name = "Async Image Save";
        const auto t_io0 = std::chrono::steady_clock::now();
        const std::string ext = make_ext(settings.output_format);
        const std::string udim_suffix = (settings.udim_tile > 0 && settings.udim_tile != 1001)
            ? ("." + std::to_string(settings.udim_tile)) : "";

        AsyncImageWriter writer(settings.async_save ? 2u : 1u);
        std::vector<std::future<bool>> futs;

        auto maybe_save = [&](const ImageBuffer& buf, const char* suffix, bool srgb) {
            if (buf.empty()) return;
            const std::string path = settings.output_dir + "/" + settings.name_prefix + "_" + suffix + udim_suffix + ext;
            if (settings.async_save) {
                futs.push_back(writer.enqueue(buf, path, settings.output_format, srgb));
            } else {
                if (save_image_file(buf, path, settings.output_format, srgb, nullptr)) {
                    out.saved_files.push_back(path);
                }
            }
        };

        maybe_save(out.normal_ts,    "normal_ts",  false);
        maybe_save(out.normal_ws,    "normal_ws",  false);
        maybe_save(out.ao,           "ao",         false);
        maybe_save(out.bent_normal,  "bent_normal",false);
        maybe_save(out.curvature,    "curvature",  false);
        maybe_save(out.thickness,    "thickness",  false);
        maybe_save(out.height,       "height",     false);
        maybe_save(out.material_id,  "mat_id",     true);
        maybe_save(out.vertex_color, "vcol",       true);
        maybe_save(out.uv_transfer,  "uv_transfer",false);
        maybe_save(out.position,     "position",   false);
        maybe_save(out.cavity,       "cavity",     false);
        maybe_save(out.edge_mask,    "edge_mask",  false);

        if (settings.async_save) {
            for (auto& f : futs) f.get();
            out.saved_files = writer.completed_paths();
        }

        const auto t_io1 = std::chrono::steady_clock::now();
        progress.io_ms.store(std::chrono::duration<double, std::milli>(t_io1 - t_io0).count(), std::memory_order_relaxed);
    }

    const auto t_end = std::chrono::steady_clock::now();
    out.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    progress.elapsed_ms.store(out.total_ms, std::memory_order_relaxed);
    progress.stage_name = "Done";
    progress.succeeded.store(true, std::memory_order_release);
    progress.finished.store(true, std::memory_order_release);
    return out;
}

} // namespace bbake
