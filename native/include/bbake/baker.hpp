#pragma once

#include "bbake/bvh.hpp"
#include "bbake/mesh_soa.hpp"
#include "bbake/types.hpp"

#include <memory>

namespace bbake {

// Main C++26 single-pass multi-map bake engine orchestrator.
// Builds the high-poly BVH once per Bake Set and executes fused tile sweeps across Morton Z-order tiles.
class BakeEngine {
public:
    BakeEngine();
    ~BakeEngine();

    // Run a complete fused bake set (synchronous on caller thread; Python releases GIL before calling).
    BakeOutput bake_set(const MeshSoA& highpoly,
                        const MeshSoA& lowpoly,
                        const BakeSettings& settings,
                        ProgressState& progress);

    // Query build & runtime hardware capabilities (Embree 4, Highway target, Vulkan GPU, TBB, mimalloc).
    static std::string capabilities_summary();
    static BuildInfo build_info() noexcept;
};

} // namespace bbake
