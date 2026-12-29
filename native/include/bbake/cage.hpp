#pragma once

#include "bbake/mesh_soa.hpp"
#include "bbake/types.hpp"

namespace bbake {

struct CageGeometry {
    AlignedVector<float> px, py, pz; // Extruded vertex positions (SoA)
    AlignedVector<float> nx, ny, nz; // Ray-casting normals (pointing outward)
};

// Build smooth-averaged or hard-geometric cage positions without mutating source mesh.
CageGeometry build_cage(const MeshSoA& lowpoly, float offset, CageMode mode);

} // namespace bbake
