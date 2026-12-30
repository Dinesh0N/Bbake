#include "bbake/baker.hpp"
#include "bbake/cage.hpp"
#include "bbake/image_io.hpp"
#include "bbake/jfa.hpp"
#include "bbake/morton.hpp"
#include "bbake/postprocess.hpp"
#include "bbake/simd_kernels.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <unordered_map>

using namespace bbake;

static MeshSoA make_plane_mesh(float z_offset, uint32_t grid, uint32_t mat_id, bool bumped) {
    MeshSoA m;
    const uint32_t side = grid + 1;
    m.px.reserve(side * side);
    m.py.reserve(side * side);
    m.pz.reserve(side * side);
    m.u.reserve(side * side);
    m.v.reserve(side * side);
    m.corner_uvs = false;
    m.has_vertex_color = true;
    m.cr.reserve(side * side);
    m.cg.reserve(side * side);
    m.cb.reserve(side * side);
    m.ca.reserve(side * side);

    for (uint32_t y = 0; y <= grid; ++y) {
        for (uint32_t x = 0; x <= grid; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(grid);
            const float v = static_cast<float>(y) / static_cast<float>(grid);
            // Keep UV island inside [0.1, 0.9] so JFA gutter dilation is exercised!
            const float uv_u = 0.1f + 0.8f * u;
            const float uv_v = 0.1f + 0.8f * v;
            const float wx = (u - 0.5f) * 2.0f;
            const float wy = (v - 0.5f) * 2.0f;
            float wz = z_offset;
            if (bumped) {
                const float r2 = wx * wx + wy * wy;
                wz += 0.08f * std::exp(-r2 * 4.0f) + 0.02f * std::sin(wx * 8.0f) * std::cos(wy * 8.0f);
            }
            m.px.push_back(wx);
            m.py.push_back(wy);
            m.pz.push_back(wz);
            m.u.push_back(uv_u);
            m.v.push_back(uv_v);
            m.cr.push_back(u);
            m.cg.push_back(v);
            m.cb.push_back(0.5f);
            m.ca.push_back(1.0f);
        }
    }

    for (uint32_t y = 0; y < grid; ++y) {
        for (uint32_t x = 0; x < grid; ++x) {
            const uint32_t i0 = y * side + x;
            const uint32_t i1 = i0 + 1;
            const uint32_t i2 = i0 + side;
            const uint32_t i3 = i2 + 1;
            m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i3);
            m.material_ids.push_back(mat_id);
            m.indices.push_back(i0); m.indices.push_back(i3); m.indices.push_back(i2);
            m.material_ids.push_back(mat_id + ((x + y) % 2));
        }
    }
    return m;
}

#define BBAKE_CHECK(cond)                                                          \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main() {
    std::cout << BakeEngine::capabilities_summary() << "\n";

    // 1. Test Morton Z-order tiling
    const auto tiles = build_morton_tiles(256, 256, 64);
    BBAKE_CHECK(tiles.size() == 16);
    BBAKE_CHECK(tiles[0].x0 == 0 && tiles[0].y0 == 0);
    BBAKE_CHECK(tiles[1].x0 == 64 && tiles[1].y0 == 0);
    BBAKE_CHECK(tiles[2].x0 == 0 && tiles[2].y0 == 64);
    BBAKE_CHECK(tiles[3].x0 == 64 && tiles[3].y0 == 64);
    std::cout << "[PASS] Morton Z-order tile ordering\n";

    // 2. Test Highway SIMD kernels
    std::vector<float> rgba = {0.2f, 0.4f, 0.6f, 1.0f, 0.8f, 0.1f, 0.0f, 0.5f};
    std::vector<float> inv(rgba.size());
    simd::invert_channel(rgba.data(), inv.data(), 2);
    BBAKE_CHECK(std::fabs(inv[0] - 0.8f) < 1e-4f);
    BBAKE_CHECK(std::fabs(inv[3] - 1.0f) < 1e-4f); // alpha preserved
    BBAKE_CHECK(std::fabs(inv[7] - 0.5f) < 1e-4f); // alpha preserved
    std::cout << "[PASS] Highway SIMD target=" << simd::active_target_name() << "\n";

    // 3. Test fused single-pass multi-map Embree 4 bake + JFA + async I/O
    MeshSoA low  = make_plane_mesh(0.0f, 4, 0, false);
    MeshSoA high = make_plane_mesh(0.01f, 48, 1, true);

    const std::string out_dir = "/tmp/bbake_cpp_test";
    std::filesystem::remove_all(out_dir);

    BakeSettings cfg;
    cfg.width = 128;
    cfg.height = 128;
    cfg.tile_size = 64;
    cfg.aa_factor = 2;
    cfg.denoise_strength = 0.35f;
    cfg.samples = 16;
    cfg.max_adaptive_samples = 32;
    cfg.use_adaptive = true;
    cfg.pattern = SamplingPattern::BlueNoise;
    cfg.cage_offset = 0.2f;
    cfg.max_ray_distance = 0.5f;
    cfg.padding_px = 10;
    cfg.map_mask = static_cast<uint32_t>(
        MapType::NormalTS | MapType::NormalWS | MapType::AO | MapType::BentNormal |
        MapType::Curvature | MapType::Thickness | MapType::Height |
        MapType::MaterialID | MapType::VertexColor | MapType::UVTransfer |
        MapType::Position | MapType::Cavity | MapType::EdgeMask
    );
    cfg.output_dir = out_dir;
    cfg.output_format = ImageFormat::EXR16F;
    cfg.async_save = true;
    cfg.name_prefix = "hero_test";

    BakeEngine engine;
    ProgressState progress;
    BakeOutput res = engine.bake_set(high, low, cfg, progress);

    BBAKE_CHECK(progress.succeeded.load());
    BBAKE_CHECK(!res.cancelled);
    BBAKE_CHECK(!res.normal_ts.empty());
    BBAKE_CHECK(!res.ao.empty());
    BBAKE_CHECK(!res.height.empty());
    BBAKE_CHECK(!res.material_id.empty());
    BBAKE_CHECK(!res.vertex_color.empty());
    BBAKE_CHECK(!res.position.empty());
    BBAKE_CHECK(!res.cavity.empty());
    BBAKE_CHECK(!res.edge_mask.empty());
    BBAKE_CHECK(res.normal_ts.width == 128 && res.normal_ts.height == 128);
    BBAKE_CHECK(res.saved_files.size() == 13);

    // Check center pixel hit and valid normal Z > 0.7
    const std::size_t mid = (64u * 128u + 64u) * 4u;
    BBAKE_CHECK(res.coverage_mask[64u * 128u + 64u] == 1);
    BBAKE_CHECK(res.normal_ts.data[mid + 2] > 0.7f);
    // Check JFA padded gutter pixel just outside UV island (u = 0.08 -> x ~ 10, inside 10px dilation of x=13)
    const std::size_t gutter = (64u * 128u + 10u) * 4u;
    BBAKE_CHECK(res.coverage_mask[64u * 128u + 10u] == 0);
    BBAKE_CHECK(res.ao.data[gutter + 3] > 0.9f); // dilated from island!

    std::cout << "[PASS] Fused 13-map bake + 2x SSAA + bilateral denoise (" << res.backend_name << "): "
              << "BVH=" << res.bvh_build_ms << "ms, Bake=" << res.bake_ms
              << "ms, JFA=" << res.jfa_ms << "ms, Total=" << res.total_ms
              << "ms, Rays=" << res.total_rays << ", Files=" << res.saved_files.size() << "\n";

    // 4. Test SIMD Channel Packing (ORM)
    ChannelPackSpec orm;
    orm.name = "ORM";
    orm.r_source = "AO";
    orm.g_source = "Curvature";
    orm.b_source = "Height";
    std::unordered_map<std::string, const ImageBuffer*> map_ptrs{
        {"AO", &res.ao}, {"Curvature", &res.curvature}, {"Height", &res.height}
    };
    ImageBuffer packed = pack_channels(map_ptrs, orm, cfg.width, cfg.height);
    BBAKE_CHECK(!packed.empty());
    BBAKE_CHECK(save_image_file(packed, out_dir + "/hero_test_ORM.png", ImageFormat::PNG8, false));
    std::cout << "[PASS] Channel packing + libspng/libpng PNG8 save\n";

    // 5. Test smooth cage extrusion
    const CageGeometry cg = build_cage(low, 0.05f, CageMode::SmoothAveraged);
    BBAKE_CHECK(cg.px.size() == low.num_vertices());
    BBAKE_CHECK(std::fabs(cg.pz[0] - 0.05f) < 1e-4f);
    std::cout << "[PASS] Smooth cage extrusion\n";

    std::cout << "\nALL C++26 BBAKE TESTS PASSED!\n";
    return 0;
}
