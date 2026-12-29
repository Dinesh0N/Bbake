#pragma once

#include "bbake/mesh_soa.hpp"
#include "bbake/types.hpp"

#include <memory>
#include <string>

namespace bbake {

struct GpuDeviceInfo {
    bool available         = false;
    bool supports_ray_query = false;
    bool supports_compute   = false;
    uint64_t vram_bytes    = 0;
    std::string name{"None"};
    std::string api{"None"};
};

// Cross-vendor GPU probe & dispatch backend (Vulkan Compute / VK_KHR_ray_query).
// Returns false cleanly when no compatible GPU exists or VRAM budget is exceeded so caller falls back to Embree 4 CPU.
class GpuBakeBackend {
public:
    GpuBakeBackend();
    ~GpuBakeBackend();

    GpuDeviceInfo probe() const;
    bool can_bake(const MeshSoA& highpoly, const MeshSoA& lowpoly, const BakeSettings& settings) const;
    bool execute_bake(const MeshSoA& highpoly,
                      const MeshSoA& lowpoly,
                      const BakeSettings& settings,
                      ProgressState& progress,
                      BakeOutput& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bbake
