# Bbake — C++26 Ultra-High-Performance Blender 5.3 Baking Extension

A ground-up C++26 / Intel Embree 4 / Google Highway SIMD / oneTBB / nanobind rewrite of the legacy pure-Python Blender baking add-on (`SimpleBake`-derived, ~20,779 LOC).

## Architecture
- **100% C++26 Backend (`native/`)**:
  - **Intel Embree 4** BVH built **once per bake set** (with portable SAH BVH fallback and 8-ray SIMD packet support).
  - **Fused Single-Pass Multi-Map Baking**: Normal (TS/WS), AO, Bent Normal, Curvature, Thickness, Height, Material ID, Vertex Color, and UV Transfer extracted from the same BVH hit record.
  - **Google Highway Dynamic SIMD Dispatch**: One binary ships AVX-512 / AVX2 / SSE4.2 / NEON kernels with runtime selection.
  - **Cache-Friendly DoD**: 64-byte aligned SoA mesh buffers, Morton Z-order 64×64 tile scheduling, `mimalloc` + per-thread linear arena allocators (zero heap allocations in the hot ray loop).
  - **oneTBB Work-Stealing Parallelism** + **OpenMP** support.
  - **Jump Flooding Algorithm (JFA)** batch UV island margin dilation (`O(log P)`).
  - **Blue-Noise (R2) & Stratified Halton** sampling with optional adaptive variance supersampling.
  - **Async Image I/O**: Background worker threads encoding 8/16-bit PNG (`libspng`/`libpng`), 16f/32f EXR (`OpenEXR`), and TGA.
  - **Pluggable GPU Backend**: Vulkan 1.2 + `VK_KHR_ray_query` shader (`native/shaders/bake_rayquery.comp`), hardware probe, and VRAM-budget guard with seamless Embree 4 CPU fallback.
- **Zero-Copy nanobind Bridge (`native/src/bindings.cpp`, `bbake/core/bridge.py`)**:
  - `foreach_get` / `foreach_set` + contiguous NumPy buffers into C++26 SoA.
  - `nb::gil_scoped_release` keeps Blender's UI 100% responsive with atomic progress & cooperative cancellation.
- **Redesigned Blender 5.3 UI (`bbake/ui/`)**:
  - Clean collapsible N-Panel (`View3D > Sidebar > Bbake`).
  - `_high`/`_low` & spatial proximity auto-matching, Bake Sets, interactive C++ cage preview, Map Presets (PBR Standard, Unreal DX+ORM, Unity HDRP, Masking/IDs), Batch Queue, and live progress bar.

## Build (Release + LTO + C++26)
```bash
CXX=g++-14 CC=gcc-14 cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
python3 tests/test_nanobind_py.py
python3 scripts/package_extension.py
```

## PGO Build
```bash
cmake -B build-pgo-gen -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DBBAKE_PGO_MODE=GENERATE
cmake --build build-pgo-gen -j$(nproc)
./build-pgo-gen/bbake_tests
cmake -B build-pgo-use -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DBBAKE_PGO_MODE=USE -DBBAKE_PGO_DIR=$(pwd)/build-pgo-gen/pgo
cmake --build build-pgo-use -j$(nproc)
```
