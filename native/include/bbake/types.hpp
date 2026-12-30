#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace bbake {

enum class MapType : uint32_t {
    None         = 0,
    NormalTS     = 1u << 0,
    NormalWS     = 1u << 1,
    AO           = 1u << 2,
    BentNormal   = 1u << 3,
    Curvature    = 1u << 4,
    Thickness    = 1u << 5,
    Height       = 1u << 6,
    MaterialID   = 1u << 7,
    VertexColor  = 1u << 8,
    UVTransfer   = 1u << 9,
    Position     = 1u << 10,
    Cavity       = 1u << 11,
    EdgeMask     = 1u << 12,
};

constexpr MapType operator|(MapType a, MapType b) noexcept {
    return static_cast<MapType>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
constexpr MapType operator&(MapType a, MapType b) noexcept {
    return static_cast<MapType>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
constexpr MapType& operator|=(MapType& a, MapType b) noexcept {
    a = a | b;
    return a;
}
constexpr bool has_map(MapType mask, MapType flag) noexcept {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(flag)) != 0u;
}

enum class SamplingPattern : uint32_t {
    Halton    = 0,
    BlueNoise = 1,
};

enum class NormalConvention : uint32_t {
    OpenGL  = 0, // +Y up
    DirectX = 1, // -Y down
};

enum class CageMode : uint32_t {
    SmoothAveraged = 0, // Averaged vertex normals (prevents UV seam splits)
    HardGeometric  = 1, // Per-corner geometric normals
};

enum class BackendKind : uint32_t {
    Auto       = 0, // Probe Vulkan/CUDA -> fallback to Embree 4 CPU
    CPU_Embree = 1,
    GPU_Vulkan = 2,
    GPU_CUDA   = 3,
};

enum class ImageFormat : uint32_t {
    PNG8   = 0,
    PNG16  = 1,
    EXR16F = 2,
    EXR32F = 3,
    TGA8   = 4,
};

struct BakeSettings {
    uint32_t width               = 1024;
    uint32_t height              = 1024;
    uint32_t tile_size           = 64;
    uint32_t aa_factor           = 1;     // 1, 2, or 4 supersampling AA factor
    uint32_t samples             = 16;
    uint32_t max_adaptive_samples = 64;
    float    adaptive_threshold  = 0.015f;
    bool     use_adaptive        = true;
    SamplingPattern pattern      = SamplingPattern::Halton;

    float    cage_offset         = 0.05f;
    float    max_ray_distance    = 0.25f;
    float    ray_bias            = 1e-4f;
    CageMode cage_mode           = CageMode::SmoothAveraged;

    float    ao_distance         = 0.5f;
    float    cavity_distance     = 0.05f;
    float    thickness_distance  = 0.5f;
    float    curvature_radius    = 0.02f;
    float    curvature_strength  = 2.0f;
    float    denoise_strength    = 0.0f;  // 0..1 edge-preserving bilateral denoise
    float    height_min          = -0.1f;
    float    height_max          = 0.1f;
    bool     height_normalize    = true;
    NormalConvention normal_conv = NormalConvention::OpenGL;

    uint32_t padding_px          = 16;
    uint32_t udim_tile           = 1001;
    uint32_t map_mask            = static_cast<uint32_t>(MapType::NormalTS | MapType::AO);
    BackendKind backend          = BackendKind::Auto;
    int32_t  num_threads         = 0; // 0 = auto (TBB)
    bool     async_save          = true;
    ImageFormat output_format    = ImageFormat::EXR16F;
    std::string output_dir;
    std::string name_prefix      = "bbake";
};

struct ProgressState {
    std::atomic<uint32_t> completed_tiles{0};
    std::atomic<uint32_t> total_tiles{0};
    std::atomic<uint32_t> active_pass{0};
    std::atomic<bool>     cancelled{false};
    std::atomic<bool>     finished{false};
    std::atomic<bool>     succeeded{false};
    std::atomic<double>   elapsed_ms{0.0};
    std::atomic<double>   bvh_build_ms{0.0};
    std::atomic<double>   raster_ms{0.0};
    std::atomic<double>   jfa_ms{0.0};
    std::atomic<double>   io_ms{0.0};
    std::atomic<uint64_t> total_rays{0};
    std::string           stage_name{"Idle"};
    std::string           backend_used{"CPU"};
    std::string           error_message{};

    void reset() noexcept {
        completed_tiles.store(0, std::memory_order_relaxed);
        total_tiles.store(0, std::memory_order_relaxed);
        active_pass.store(0, std::memory_order_relaxed);
        cancelled.store(false, std::memory_order_relaxed);
        finished.store(false, std::memory_order_relaxed);
        succeeded.store(false, std::memory_order_relaxed);
        elapsed_ms.store(0.0, std::memory_order_relaxed);
        bvh_build_ms.store(0.0, std::memory_order_relaxed);
        raster_ms.store(0.0, std::memory_order_relaxed);
        jfa_ms.store(0.0, std::memory_order_relaxed);
        io_ms.store(0.0, std::memory_order_relaxed);
        total_rays.store(0, std::memory_order_relaxed);
        stage_name = "Preparing";
        error_message.clear();
    }

    float fraction() const noexcept {
        const uint32_t tot = total_tiles.load(std::memory_order_relaxed);
        if (tot == 0) return 0.0f;
        const uint32_t done = completed_tiles.load(std::memory_order_relaxed);
        return static_cast<float>(done) / static_cast<float>(tot);
    }
};

struct ImageBuffer {
    uint32_t width    = 0;
    uint32_t height   = 0;
    uint32_t channels = 4; // RGBA float32 interleaved for zero-copy Blender image.pixels.foreach_set
    std::vector<float> data;

    void allocate(uint32_t w, uint32_t h, uint32_t ch = 4, float init_val = 0.0f) {
        width = w;
        height = h;
        channels = ch;
        data.assign(static_cast<std::size_t>(w) * h * ch, init_val);
    }

    bool empty() const noexcept { return data.empty(); }
};

struct BakeOutput {
    std::string backend_name;
    std::string simd_target;
    double bvh_build_ms = 0.0;
    double bake_ms      = 0.0;
    double jfa_ms       = 0.0;
    double total_ms     = 0.0;
    uint64_t total_rays = 0;
    bool cancelled      = false;
    bool fallback_from_gpu = false;

    ImageBuffer normal_ts;
    ImageBuffer normal_ws;
    ImageBuffer ao;
    ImageBuffer bent_normal;
    ImageBuffer curvature;
    ImageBuffer thickness;
    ImageBuffer height;
    ImageBuffer material_id;
    ImageBuffer vertex_color;
    ImageBuffer uv_transfer;
    ImageBuffer position;
    ImageBuffer cavity;
    ImageBuffer edge_mask;
    std::vector<uint8_t> coverage_mask; // 1 = baked texel, 0 = empty gutter
    std::vector<std::string> saved_files;
};

struct ChannelPackSpec {
    std::string name = "ORM";
    std::string r_source = "AO";
    std::string g_source = "Roughness";
    std::string b_source = "Metalness";
    std::string a_source = "None";
    float default_r = 1.0f;
    float default_g = 0.5f;
    float default_b = 0.0f;
    float default_a = 1.0f;
    bool invert_r = false;
    bool invert_g = false;
    bool invert_b = false;
    bool invert_a = false;
};

} // namespace bbake
