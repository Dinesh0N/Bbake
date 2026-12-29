#include "bbake/cage.hpp"

#include <algorithm>
#include <cmath>

namespace bbake {

void MeshSoA::ensure_normals_and_tangents() {
    const std::size_t nverts = px.size();
    const std::size_t ntris  = indices.size() / 3;

    if (nx.size() != nverts || ny.size() != nverts || nz.size() != nverts) {
        nx.assign(nverts, 0.0f);
        ny.assign(nverts, 0.0f);
        nz.assign(nverts, 0.0f);

        for (std::size_t t = 0; t < ntris; ++t) {
            const uint32_t i0 = indices[t * 3 + 0];
            const uint32_t i1 = indices[t * 3 + 1];
            const uint32_t i2 = indices[t * 3 + 2];
            const Vec3 p0 = vertex_pos(i0);
            const Vec3 p1 = vertex_pos(i1);
            const Vec3 p2 = vertex_pos(i2);
            const Vec3 fn = cross(p1 - p0, p2 - p0); // area-weighted face normal
            nx[i0] += fn.x; ny[i0] += fn.y; nz[i0] += fn.z;
            nx[i1] += fn.x; ny[i1] += fn.y; nz[i1] += fn.z;
            nx[i2] += fn.x; ny[i2] += fn.y; nz[i2] += fn.z;
        }

        for (std::size_t i = 0; i < nverts; ++i) {
            const Vec3 n = normalize_safe({nx[i], ny[i], nz[i]});
            nx[i] = n.x; ny[i] = n.y; nz[i] = n.z;
        }
    }

    if (tx.size() != nverts || ty.size() != nverts || tz.size() != nverts || tsign.size() != nverts) {
        tx.assign(nverts, 0.0f);
        ty.assign(nverts, 0.0f);
        tz.assign(nverts, 0.0f);
        tsign.assign(nverts, 1.0f);

        AlignedVector<float> bx, by, bz;
        bx.assign(nverts, 0.0f);
        by.assign(nverts, 0.0f);
        bz.assign(nverts, 0.0f);

        if (!u.empty() && !v.empty()) {
            for (std::size_t t = 0; t < ntris; ++t) {
                const uint32_t i0 = indices[t * 3 + 0];
                const uint32_t i1 = indices[t * 3 + 1];
                const uint32_t i2 = indices[t * 3 + 2];

                const Vec3 e1 = vertex_pos(i1) - vertex_pos(i0);
                const Vec3 e2 = vertex_pos(i2) - vertex_pos(i0);

                float u0, v0, u1, v1, u2, v2;
                if (corner_uvs) {
                    const std::size_t b = t * 3;
                    u0 = u[b];     v0 = v[b];
                    u1 = u[b + 1]; v1 = v[b + 1];
                    u2 = u[b + 2]; v2 = v[b + 2];
                } else {
                    u0 = u[i0]; v0 = v[i0];
                    u1 = u[i1]; v1 = v[i1];
                    u2 = u[i2]; v2 = v[i2];
                }

                const float du1 = u1 - u0;
                const float dv1 = v1 - v0;
                const float du2 = u2 - u0;
                const float dv2 = v2 - v0;
                const float det = du1 * dv2 - du2 * dv1;
                if (std::fabs(det) < 1e-12f) continue;

                const float inv_det = 1.0f / det;
                const Vec3 tan{
                    (e1.x * dv2 - e2.x * dv1) * inv_det,
                    (e1.y * dv2 - e2.y * dv1) * inv_det,
                    (e1.z * dv2 - e2.z * dv1) * inv_det
                };
                const Vec3 bitan{
                    (e2.x * du1 - e1.x * du2) * inv_det,
                    (e2.y * du1 - e1.y * du2) * inv_det,
                    (e2.z * du1 - e1.z * du2) * inv_det
                };

                tx[i0] += tan.x; ty[i0] += tan.y; tz[i0] += tan.z;
                tx[i1] += tan.x; ty[i1] += tan.y; tz[i1] += tan.z;
                tx[i2] += tan.x; ty[i2] += tan.y; tz[i2] += tan.z;

                bx[i0] += bitan.x; by[i0] += bitan.y; bz[i0] += bitan.z;
                bx[i1] += bitan.x; by[i1] += bitan.y; bz[i1] += bitan.z;
                bx[i2] += bitan.x; by[i2] += bitan.y; bz[i2] += bitan.z;
            }
        }

        for (std::size_t i = 0; i < nverts; ++i) {
            const Vec3 n{nx[i], ny[i], nz[i]};
            Vec3 t{tx[i], ty[i], tz[i]};
            // Gram-Schmidt orthogonalize
            t = t - n * dot(n, t);
            if (dot(t, t) < 1e-12f) {
                const Vec3 ref = (std::fabs(n.x) < 0.9f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
                t = cross(ref, n);
            }
            t = normalize_safe(t, {1.0f, 0.0f, 0.0f});
            const Vec3 b{bx[i], by[i], bz[i]};
            const float sign = (dot(cross(n, t), b) < 0.0f) ? -1.0f : 1.0f;
            tx[i] = t.x; ty[i] = t.y; tz[i] = t.z;
            tsign[i] = sign;
        }
    }
}

CageGeometry build_cage(const MeshSoA& lowpoly, float offset, CageMode mode) {
    CageGeometry cage;
    const std::size_t nverts = lowpoly.num_vertices();
    const std::size_t ntris  = lowpoly.num_triangles();

    cage.px.resize(nverts);
    cage.py.resize(nverts);
    cage.pz.resize(nverts);
    cage.nx.assign(nverts, 0.0f);
    cage.ny.assign(nverts, 0.0f);
    cage.nz.assign(nverts, 0.0f);

    // Compute smooth averaged normals across all faces sharing a vertex (prevents split-edge cage misses)
    if (mode == CageMode::SmoothAveraged) {
        for (std::size_t t = 0; t < ntris; ++t) {
            const uint32_t i0 = lowpoly.indices[t * 3 + 0];
            const uint32_t i1 = lowpoly.indices[t * 3 + 1];
            const uint32_t i2 = lowpoly.indices[t * 3 + 2];
            const Vec3 fn = normalize_safe(cross(
                lowpoly.vertex_pos(i1) - lowpoly.vertex_pos(i0),
                lowpoly.vertex_pos(i2) - lowpoly.vertex_pos(i0)
            ));
            cage.nx[i0] += fn.x; cage.ny[i0] += fn.y; cage.nz[i0] += fn.z;
            cage.nx[i1] += fn.x; cage.ny[i1] += fn.y; cage.nz[i1] += fn.z;
            cage.nx[i2] += fn.x; cage.ny[i2] += fn.y; cage.nz[i2] += fn.z;
        }
        for (std::size_t i = 0; i < nverts; ++i) {
            const Vec3 n = normalize_safe({cage.nx[i], cage.ny[i], cage.nz[i]},
                                          lowpoly.vertex_normal(static_cast<uint32_t>(i)));
            cage.nx[i] = n.x; cage.ny[i] = n.y; cage.nz[i] = n.z;
        }
    } else {
        for (std::size_t i = 0; i < nverts; ++i) {
            const Vec3 n = lowpoly.vertex_normal(static_cast<uint32_t>(i));
            cage.nx[i] = n.x; cage.ny[i] = n.y; cage.nz[i] = n.z;
        }
    }

    for (std::size_t i = 0; i < nverts; ++i) {
        cage.px[i] = lowpoly.px[i] + cage.nx[i] * offset;
        cage.py[i] = lowpoly.py[i] + cage.ny[i] * offset;
        cage.pz[i] = lowpoly.pz[i] + cage.nz[i] * offset;
    }

    return cage;
}

} // namespace bbake
