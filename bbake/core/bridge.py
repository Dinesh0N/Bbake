"""Zero-copy Blender 5.3 <-> nanobind C++26 data bridge."""

from __future__ import annotations

from typing import Optional
import numpy as np

from .. import NATIVE_MODULE, NATIVE_ERROR


def require_native():
    if NATIVE_MODULE is None:
        raise RuntimeError(
            f"Bbake native C++26 module (_bbake_native) is not loaded: {NATIVE_ERROR}"
        )
    return NATIVE_MODULE


def mesh_to_soa(obj, depsgraph=None, uv_layer_name: str = ""):
    """Transfer a Blender Mesh object into a C++26 64-byte aligned SoA Mesh via foreach_get & NumPy."""
    native = require_native()
    eval_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    mesh = eval_obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        nverts = len(mesh.vertices)
        ntris = len(mesh.loop_triangles)
        if nverts == 0 or ntris == 0:
            raise ValueError(f"Mesh '{obj.name}' has no geometry.")

        # World-space vertex positions (zero Python per-vertex loops)
        pos = np.empty(nverts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", pos)
        pos = pos.reshape((nverts, 3))

        mat = np.array(eval_obj.matrix_world, dtype=np.float32)
        pos = (pos @ mat[:3, :3].T) + mat[:3, 3]
        pos = np.ascontiguousarray(pos, dtype=np.float32)

        # Triangle vertex indices
        indices = np.empty(ntris * 3, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("vertices", indices)

        # Per-vertex normals transformed to world space
        normals = np.empty(nverts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("normal", normals)
        normals = normals.reshape((nverts, 3))
        rot = np.linalg.inv(mat[:3, :3]).T
        normals = np.ascontiguousarray(normals @ rot.T, dtype=np.float32)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(norms, 1e-8), dtype=np.float32)

        # Per-triangle corner UVs (aligned to loop_triangles for zero seam corruption)
        uvs = None
        corner_uvs = False
        uv_layer = None
        if uv_layer_name and uv_layer_name in mesh.uv_layers:
            uv_layer = mesh.uv_layers[uv_layer_name]
        elif mesh.uv_layers.active:
            uv_layer = mesh.uv_layers.active

        if uv_layer is not None:
            loop_count = len(mesh.loops)
            all_uvs = np.empty(loop_count * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", all_uvs)
            all_uvs = all_uvs.reshape((loop_count, 2))
            tri_loops = np.empty(ntris * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("loops", tri_loops)
            uvs = np.ascontiguousarray(all_uvs[tri_loops], dtype=np.float32)
            corner_uvs = True

        # Per-triangle material indices (for Colour ID map)
        mat_ids = np.empty(ntris, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("material_index", mat_ids)

        # Optional per-corner vertex colors (Color Attributes in Blender 5.3)
        vcols = None
        color_attr = mesh.color_attributes.active_color
        if color_attr is not None and color_attr.domain == "CORNER":
            loop_count = len(mesh.loops)
            raw_col = np.empty(loop_count * 4, dtype=np.float32)
            color_attr.data.foreach_get("color", raw_col)
            raw_col = raw_col.reshape((loop_count, 4))
            tri_loops = np.empty(ntris * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("loops", tri_loops)
            vcols = np.ascontiguousarray(raw_col[tri_loops], dtype=np.float32)

        return native.make_mesh(
            positions=pos,
            indices=indices,
            normals=normals,
            uvs=uvs,
            corner_uvs=corner_uvs,
            material_ids=mat_ids,
            vertex_colors=vcols,
        )
    finally:
        eval_obj.to_mesh_clear()


def numpy_to_blender_image(name: str, arr: np.ndarray, colorspace: str = "Non-Color"):
    """Load a (H, W, 4) float32 NumPy array into a Blender Image via foreach_set (zero Python pixel loop)."""
    import bpy

    h, w, _ = arr.shape
    img = bpy.data.images.get(name)
    if img is None or img.size[0] != w or img.size[1] != h:
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.pack()
    img.update()
    return img


def build_settings_from_props(props, output_dir: str = "", prefix: str = "bbake"):
    """Convert Blender BbakeProps into a C++26 BakeSettings struct."""
    native = require_native()
    s = native.BakeSettings()
    s.width = int(props.resolution_x)
    s.height = int(props.resolution_y)
    s.tile_size = int(props.tile_size)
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
    s.thickness_distance = float(props.thickness_distance)
    s.curvature_radius = float(props.curvature_radius)
    s.curvature_strength = float(props.curvature_strength)
    s.height_min = float(props.height_min)
    s.height_max = float(props.height_max)
    s.normal_conv = (
        native.NormalConvention.DirectX
        if props.normal_format == "DIRECTX"
        else native.NormalConvention.OpenGL
    )
    s.padding_px = int(props.padding_px)
    s.async_save = bool(props.async_save)
    s.output_dir = output_dir
    s.name_prefix = prefix

    fmt_map = {
        "PNG8": native.ImageFormat.PNG8,
        "PNG16": native.ImageFormat.PNG16,
        "EXR16F": native.ImageFormat.EXR16F,
        "EXR32F": native.ImageFormat.EXR32F,
        "TGA8": native.ImageFormat.TGA8,
    }
    s.output_format = fmt_map.get(props.output_format, native.ImageFormat.EXR16F)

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
    s.map_mask = mask
    return s
