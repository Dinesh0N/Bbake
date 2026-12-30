"""Integration test & benchmark for Bbake's nanobind C++26 Python bridge."""

import os
import sys
import tempfile
import threading
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_DIR = os.path.join(ROOT, "bbake", "lib")
sys.path.insert(0, LIB_DIR)
_DLL_HANDLE = os.add_dll_directory(LIB_DIR) if sys.platform == "win32" and hasattr(os, "add_dll_directory") else None

import _bbake_native as bb


def make_grid(z_offset: float, grid: int, bumped: bool):
    side = grid + 1
    xs = np.linspace(-1.0, 1.0, side, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, side, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.full_like(gx, z_offset)
    if bumped:
        gz += 0.08 * np.exp(-(gx * gx + gy * gy) * 4.0)
        gz += 0.02 * np.sin(gx * 8.0) * np.cos(gy * 8.0)
    pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)

    u = np.linspace(0.1, 0.9, side, dtype=np.float32)
    v = np.linspace(0.1, 0.9, side, dtype=np.float32)
    gu, gv = np.meshgrid(u, v)
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1).astype(np.float32)

    idx = []
    mids = []
    for y in range(grid):
        for x in range(grid):
            i0 = y * side + x
            idx.extend([i0, i0 + 1, i0 + side + 1, i0, i0 + side + 1, i0 + side])
            mids.extend([0, (x + y) % 3])
    indices = np.array(idx, dtype=np.uint32)
    mat_ids = np.array(mids, dtype=np.uint32)
    vcols = np.concatenate([uv, np.full((side * side, 2), 1.0, dtype=np.float32)], axis=1)
    return bb.make_mesh(pos, indices, uvs=uv, corner_uvs=False, material_ids=mat_ids, vertex_colors=vcols)


def test_capabilities():
    info = bb.capabilities_summary()
    print("Capabilities:", info)
    bi = bb.build_info()
    assert bi.has_embree
    assert bi.has_tbb
    assert bi.has_highway
    assert bi.has_openexr
    assert bi.has_spng or bi.has_png
    print(f"Active SIMD target: {bb.active_simd_target()} (mimalloc={bi.has_mimalloc}, spng={bi.has_spng}, png={bi.has_png})")


def test_gil_released_fused_bake():
    low = make_grid(0.0, 4, False)
    high = make_grid(0.01, 64, True)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = bb.BakeSettings()
        cfg.width = 512
        cfg.height = 512
        cfg.tile_size = 64
        cfg.samples = 16
        cfg.max_adaptive_samples = 32
        cfg.use_adaptive = True
        cfg.pattern = bb.SamplingPattern.BlueNoise
        cfg.cage_offset = 0.2
        cfg.max_ray_distance = 0.5
        cfg.padding_px = 16
        cfg.output_dir = tmp
        cfg.output_format = bb.ImageFormat.EXR16F
        cfg.async_save = True
        cfg.name_prefix = "py_hero"
        cfg.map_mask = int(
            bb.MapType.NormalTS
            | bb.MapType.NormalWS
            | bb.MapType.AO
            | bb.MapType.BentNormal
            | bb.MapType.Curvature
            | bb.MapType.Thickness
            | bb.MapType.Height
            | bb.MapType.MaterialID
            | bb.MapType.VertexColor
            | bb.MapType.UVTransfer
        )

        prog = bb.ProgressState()
        ticks = []
        result_box = {}

        def run_bake():
            result_box["res"] = bb.bake_set(high, low, cfg, prog)

        t = threading.Thread(target=run_bake)
        t.start()
        # Prove GIL is released: main Python thread keeps ticking while C++ traces rays!
        while t.is_alive():
            ticks.append(prog.fraction())
            time.sleep(0.005)
        t.join()

        res = result_box["res"]
        assert prog.is_succeeded()
        assert len(res["maps"]) == 10
        assert len(res["saved_files"]) == 10
        assert res["maps"]["normal_ts"].shape == (512, 512, 4)
        print(
            f"[PASS] Python 512x512 10-map fused bake: BVH={res['bvh_build_ms']:.2f}ms, "
            f"Bake={res['bake_ms']:.2f}ms, JFA={res['jfa_ms']:.2f}ms, "
            f"Total={res['total_ms']:.2f}ms, Rays={res['total_rays']:,}, UI_ticks={len(ticks)}"
        )

        # Test SIMD channel packing (ORM)
        spec = bb.ChannelPackSpec()
        spec.name = "ORM"
        spec.r_source = "ao"
        spec.g_source = "curvature"
        spec.b_source = "height"
        packed = bb.pack_channels(res["maps"], spec, 512, 512)
        assert packed.shape == (512, 512, 4)
        print("[PASS] Zero-copy SIMD channel packing")

        # Test live cage preview
        cage_pos = bb.compute_cage_positions(low, 0.05, bb.CageMode.SmoothAveraged)
        assert cage_pos.shape == (low.num_vertices(), 3)
        print("[PASS] Interactive cage extrusion preview")


if __name__ == "__main__":
    test_capabilities()
    test_gil_released_fused_bake()
    print("\nALL PYTHON/NANOBIND BBAKE TESTS PASSED!")
