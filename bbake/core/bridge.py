"""Zero-copy Blender 5.3 <-> nanobind C++26 data bridge + UDIM / multi-mesh / UV health helpers."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import numpy as np

from .. import NATIVE_MODULE, NATIVE_ERROR


def require_native():
    if NATIVE_MODULE is None:
        raise RuntimeError(
            f"Bbake native C++26 module (_bbake_native) is not loaded: {NATIVE_ERROR}"
        )
    return NATIVE_MODULE


def _extract_mesh_arrays(obj, depsgraph=None, uv_layer_name: str = ""):
    eval_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mesh = eval_obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        nverts = len(mesh.vertices)
        ntris = len(mesh.loop_triangles)
        if nverts == 0 or ntris == 0:
            raise ValueError(f"Mesh '{obj.name}' has no geometry.")

        pos = np.empty(nverts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", pos)
        pos = pos.reshape((nverts, 3))
        mat = np.array(eval_obj.matrix_world, dtype=np.float32)
        pos = np.ascontiguousarray((pos @ mat[:3, :3].T) + mat[:3, 3], dtype=np.float32)

        indices = np.empty(ntris * 3, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("vertices", indices)

        normals = np.empty(nverts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("normal", normals)
        normals = normals.reshape((nverts, 3))
        rot = np.linalg.inv(mat[:3, :3]).T
        normals = np.ascontiguousarray(normals @ rot.T, dtype=np.float32)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(norms, 1e-8), dtype=np.float32)

        uvs = None
        corner_uvs = False
        uv_layer = None
        if uv_layer_name and uv_layer_name in mesh.uv_layers:
            uv_layer = mesh.uv_layers[uv_layer_name]
        elif mesh.uv_layers.active:
            uv_layer = mesh.uv_layers.active

        tri_loops = np.empty(ntris * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_loops)

        if uv_layer is not None:
            loop_count = len(mesh.loops)
            all_uvs = np.empty(loop_count * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", all_uvs)
            all_uvs = all_uvs.reshape((loop_count, 2))
            uvs = np.ascontiguousarray(all_uvs[tri_loops], dtype=np.float32)
            corner_uvs = True

        mat_ids = np.empty(ntris, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("material_index", mat_ids)

        vcols = None
        color_attr = mesh.color_attributes.active_color
        if color_attr is not None and color_attr.domain == "CORNER":
            loop_count = len(mesh.loops)
            raw_col = np.empty(loop_count * 4, dtype=np.float32)
            color_attr.data.foreach_get("color", raw_col)
            raw_col = raw_col.reshape((loop_count, 4))
            vcols = np.ascontiguousarray(raw_col[tri_loops], dtype=np.float32)

        return pos, indices, normals, uvs, corner_uvs, mat_ids, vcols
    finally:
        eval_obj.to_mesh_clear()


def mesh_to_soa(obj, depsgraph=None, uv_layer_name: str = ""):
    """Transfer a Blender Mesh object into a C++26 64-byte aligned SoA Mesh via foreach_get & NumPy."""
    native = require_native()
    pos, indices, normals, uvs, corner_uvs, mat_ids, vcols = _extract_mesh_arrays(
        obj, depsgraph=depsgraph, uv_layer_name=uv_layer_name
    )
    return native.make_mesh(
        positions=pos,
        indices=indices,
        normals=normals,
        uvs=uvs,
        corner_uvs=corner_uvs,
        material_ids=mat_ids,
        vertex_colors=vcols,
    )


def merge_meshes_soa(objs: Sequence, depsgraph=None, uv_layer_name: str = ""):
    """Merge multiple high-poly Blender Mesh objects into one C++26 Embree 4 SoA mesh."""
    native = require_native()
    valid = [o for o in objs if o is not None and getattr(o, "type", None) == "MESH"]
    if not valid:
        raise ValueError("No valid mesh objects to merge.")
    if len(valid) == 1:
        return mesh_to_soa(valid[0], depsgraph=depsgraph, uv_layer_name=uv_layer_name)

    pos_list, idx_list, nrm_list, mid_list = [], [], [], []
    uv_list, vcol_list = [], []
    any_uv = False
    any_vcol = False
    v_offset = 0
    m_offset = 0

    for obj in valid:
        pos, indices, normals, uvs, _c_uv, mat_ids, vcols = _extract_mesh_arrays(
            obj, depsgraph=depsgraph, uv_layer_name=uv_layer_name
        )
        pos_list.append(pos)
        idx_list.append(indices + np.uint32(v_offset))
        nrm_list.append(normals)
        # Offset material IDs per object so MaterialID map stays distinct across merged high-poly parts
        max_m = int(mat_ids.max()) if mat_ids.size > 0 else 0
        mid_list.append(mat_ids + np.uint32(m_offset))
        m_offset += max_m + 1
        v_offset += pos.shape[0]

        if uvs is not None:
            any_uv = True
            uv_list.append(uvs)
        else:
            uv_list.append(np.zeros((indices.shape[0], 2), dtype=np.float32))

        if vcols is not None:
            any_vcol = True
            vcol_list.append(vcols)
        else:
            vcol_list.append(np.ones((indices.shape[0], 4), dtype=np.float32))

    return native.make_mesh(
        positions=np.ascontiguousarray(np.concatenate(pos_list, axis=0), dtype=np.float32),
        indices=np.ascontiguousarray(np.concatenate(idx_list, axis=0), dtype=np.uint32),
        normals=np.ascontiguousarray(np.concatenate(nrm_list, axis=0), dtype=np.float32),
        uvs=np.ascontiguousarray(np.concatenate(uv_list, axis=0), dtype=np.float32) if any_uv else None,
        corner_uvs=True,
        material_ids=np.ascontiguousarray(np.concatenate(mid_list, axis=0), dtype=np.uint32),
        vertex_colors=np.ascontiguousarray(np.concatenate(vcol_list, axis=0), dtype=np.float32) if any_vcol else None,
    )


def detect_udim_tiles(obj, uv_layer_name: str = "") -> List[int]:
    """Detect all occupied UDIM tiles (e.g. [1001, 1002]) for a mesh."""
    mesh = obj.data
    uv_layer = (
        mesh.uv_layers[uv_layer_name]
        if uv_layer_name and uv_layer_name in mesh.uv_layers
        else mesh.uv_layers.active
    )
    if uv_layer is None or len(mesh.loops) == 0:
        return [1001]
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    uvs = uvs.reshape((-1, 2))
    # Clamp tiny border epsilons cleanly
    u_tile = np.floor(np.maximum(uvs[:, 0] - 1e-4, 0.0)).astype(np.int32)
    v_tile = np.floor(np.maximum(uvs[:, 1] - 1e-4, 0.0)).astype(np.int32)
    u_tile = np.clip(u_tile, 0, 9)
    v_tile = np.clip(v_tile, 0, 99)
    tiles = np.unique(1001 + u_tile + v_tile * 10)
    return [int(t) for t in tiles] if tiles.size > 0 else [1001]


def analyze_uv_health(obj) -> str:
    """Quick UV sanity report for a low-poly bake target."""
    mesh = obj.data
    if not mesh.uv_layers or mesh.uv_layers.active is None:
        return f"{obj.name}: MISSING UV map!"
    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active
    nloops = len(mesh.loops)
    uvs = np.empty(nloops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    uvs = uvs.reshape((-1, 2))
    tiles = detect_udim_tiles(obj)
    oob = int(np.sum((uvs[:, 0] < -1e-3) | (uvs[:, 1] < -1e-3)))
    tri_loops = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", tri_loops)
    tuv = uvs[tri_loops].reshape((-1, 3, 2))
    areas = 0.5 * np.abs(
        (tuv[:, 1, 0] - tuv[:, 0, 0]) * (tuv[:, 2, 1] - tuv[:, 0, 1])
        - (tuv[:, 2, 0] - tuv[:, 0, 0]) * (tuv[:, 1, 1] - tuv[:, 0, 1])
    )
    degen = int(np.sum(areas < 1e-8))
    return (
        f"{obj.name} [{uv_layer.name}]: {len(tiles)} UDIM(s) {tiles}, "
        f"{degen} degenerate tri(s), {oob} negative-UV loop(s)"
    )


def numpy_to_blender_image(name: str, arr: np.ndarray, colorspace: str = "Non-Color"):
    """Load a (H, W, 4) float32 NumPy array into a Blender Image via foreach_set (zero Python pixel loop)."""
    import bpy

    h, w, _ = arr.shape
    img = bpy.data.images.get(name)
    if img is None or img.size[0] != w or img.size[1] != h:
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=True)
    try:
        img.colorspace_settings.name = colorspace
    except TypeError:
        img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.pack()
    img.update()
    return img


def get_image_format_enum(props):
    native = require_native()
    fmt_map = {
        "PNG8": native.ImageFormat.PNG8,
        "PNG16": native.ImageFormat.PNG16,
        "EXR16F": native.ImageFormat.EXR16F,
        "EXR32F": native.ImageFormat.EXR32F,
        "TGA8": native.ImageFormat.TGA8,
    }
    return fmt_map.get(props.output_format, native.ImageFormat.EXR16F)


def build_settings_from_props(props, output_dir: str = "", prefix: str = "bbake", udim_tile: int = 1001):
    """Convert Blender BbakeProps into a C++26 BakeSettings struct."""
    native = require_native()
    s = native.BakeSettings()
    s.width = int(props.resolution_x)
    s.height = int(props.resolution_y)
    s.tile_size = int(props.tile_size)
    s.aa_factor = int(props.aa_factor)
    s.samples = int(props.samples)
    s.max_adaptive_samples = int(props.max_adaptive_samples)
    s.adaptive_threshold = float(props.adaptive_threshold)
    s.use_adaptive = bool(props.use_adaptive)
    s.pattern = (
        native.SamplingPattern.BlueNoise
        if props.sampling_pattern == "BLUE_NOISE"
        else native.SamplingPattern.Halton
    )
    s.cage_offset = float(props.cage_offset)
    s.max_ray_distance = float(props.max_ray_distance)
    s.cage_mode = (
        native.CageMode.HardGeometric
        if props.cage_mode == "HARD"
        else native.CageMode.SmoothAveraged
    )
    s.ao_distance = float(props.ao_distance)
    s.cavity_distance = float(props.cavity_distance)
    s.thickness_distance = float(props.thickness_distance)
    s.curvature_radius = float(props.curvature_radius)
    s.curvature_strength = float(props.curvature_strength)
    s.denoise_strength = float(props.denoise_strength)
    s.height_min = float(props.height_min)
    s.height_max = float(props.height_max)
    s.normal_conv = (
        native.NormalConvention.DirectX
        if props.normal_format == "DIRECTX"
        else native.NormalConvention.OpenGL
    )
    s.padding_px = int(props.padding_px)
    s.udim_tile = int(udim_tile)
    s.async_save = bool(props.async_save)
    s.output_dir = output_dir
    s.name_prefix = prefix
    s.output_format = get_image_format_enum(props)

    backend_map = {
        "AUTO": native.BackendKind.Auto,
        "CPU_EMBREE": native.BackendKind.CPU_Embree,
        "GPU_VULKAN": native.BackendKind.GPU_Vulkan,
    }
    s.backend = backend_map.get(props.backend, native.BackendKind.Auto)

    mask = 0
    if props.bake_normal_ts:   mask |= int(native.MapType.NormalTS)
    if props.bake_normal_ws:   mask |= int(native.MapType.NormalWS)
    if props.bake_ao:          mask |= int(native.MapType.AO)
    if props.bake_bent_normal: mask |= int(native.MapType.BentNormal)
    if props.bake_curvature:   mask |= int(native.MapType.Curvature)
    if props.bake_thickness:   mask |= int(native.MapType.Thickness)
    if props.bake_height:      mask |= int(native.MapType.Height)
    if props.bake_material_id: mask |= int(native.MapType.MaterialID)
    if props.bake_vertex_col:  mask |= int(native.MapType.VertexColor)
    if props.bake_uv_transfer: mask |= int(native.MapType.UVTransfer)
    if props.bake_position:    mask |= int(native.MapType.Position)
    if props.bake_cavity:      mask |= int(native.MapType.Cavity)
    if props.bake_edge_mask:   mask |= int(native.MapType.EdgeMask)
    s.map_mask = mask
    return s
