"""Full Blender 5.3 EEVEE & Cycles shader/PBR/AOV/Node/Lightmap bake bridge.

Routes every baked buffer through Bbake's C++26 JFA padding, SIMD post-processing
(Roughness->Glossy, Coat Roughness->Glossy, Diffuse*AO, Normal flip, bilateral denoise,
AA downsample, channel packing), and asynchronous PNG/EXR/TGA disk encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class PBRSocketSpec:
    key: str
    label: str
    socket_names: Tuple[str, ...]
    colorspace: str = "Non-Color"
    default_rgba: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    special_kind: str = "SOCKET"  # SOCKET | EMIT_HDR | BUMP | DISPLACEMENT | CYCLES_PASS


# Complete Blender 5.3 Principled BSDF (OpenPBR) + Special map registry
PBR_SOCKET_SPECS: Dict[str, PBRSocketSpec] = {
    "base_color": PBRSocketSpec(
        "base_color", "Base Color", ("Base Color",), "sRGB", (0.8, 0.8, 0.8, 1.0)
    ),
    "metallic": PBRSocketSpec(
        "metallic", "Metallic", ("Metallic",), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "roughness": PBRSocketSpec(
        "roughness", "Roughness", ("Roughness",), "Non-Color", (0.5, 0.5, 0.5, 1.0)
    ),
    "specular": PBRSocketSpec(
        "specular", "Specular IOR Level", ("Specular IOR Level", "Specular"), "Non-Color", (0.5, 0.5, 0.5, 1.0)
    ),
    "specular_tint": PBRSocketSpec(
        "specular_tint", "Specular Tint", ("Specular Tint",), "sRGB", (1.0, 1.0, 1.0, 1.0)
    ),
    "transmission": PBRSocketSpec(
        "transmission", "Transmission Weight", ("Transmission Weight", "Transmission"), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "ior": PBRSocketSpec(
        "ior", "IOR", ("IOR",), "Non-Color", (1.5, 1.5, 1.5, 1.0)
    ),
    "coat_weight": PBRSocketSpec(
        "coat_weight", "Coat Weight", ("Coat Weight", "Clearcoat"), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "coat_roughness": PBRSocketSpec(
        "coat_roughness", "Coat Roughness", ("Coat Roughness", "Clearcoat Roughness"), "Non-Color", (0.03, 0.03, 0.03, 1.0)
    ),
    "coat_ior": PBRSocketSpec(
        "coat_ior", "Coat IOR", ("Coat IOR",), "Non-Color", (1.5, 1.5, 1.5, 1.0)
    ),
    "coat_tint": PBRSocketSpec(
        "coat_tint", "Coat Tint", ("Coat Tint",), "sRGB", (1.0, 1.0, 1.0, 1.0)
    ),
    "coat_normal": PBRSocketSpec(
        "coat_normal", "Coat Normal", ("Coat Normal",), "Non-Color", (0.5, 0.5, 1.0, 1.0)
    ),
    "alpha": PBRSocketSpec(
        "alpha", "Alpha / Opacity", ("Alpha",), "Non-Color", (1.0, 1.0, 1.0, 1.0)
    ),
    "emission": PBRSocketSpec(
        "emission", "Emission Color", ("Emission Color", "Emission"), "sRGB", (0.0, 0.0, 0.0, 1.0)
    ),
    "emission_strength": PBRSocketSpec(
        "emission_strength", "Emission Strength", ("Emission Strength",), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "emission_hdr": PBRSocketSpec(
        "emission_hdr", "Emission (HDR)", ("Emission Color",), "Linear Rec.709", (0.0, 0.0, 0.0, 1.0), "EMIT_HDR"
    ),
    "sss_weight": PBRSocketSpec(
        "sss_weight", "Subsurface Weight", ("Subsurface Weight", "Subsurface"), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "sss_scale": PBRSocketSpec(
        "sss_scale", "Subsurface Scale", ("Subsurface Scale",), "Non-Color", (0.05, 0.05, 0.05, 1.0)
    ),
    "sss_radius": PBRSocketSpec(
        "sss_radius", "Subsurface Radius", ("Subsurface Radius",), "Non-Color", (1.0, 0.2, 0.1, 1.0)
    ),
    "sheen_weight": PBRSocketSpec(
        "sheen_weight", "Sheen Weight", ("Sheen Weight", "Sheen"), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "sheen_roughness": PBRSocketSpec(
        "sheen_roughness", "Sheen Roughness", ("Sheen Roughness",), "Non-Color", (0.5, 0.5, 0.5, 1.0)
    ),
    "sheen_tint": PBRSocketSpec(
        "sheen_tint", "Sheen Tint", ("Sheen Tint",), "sRGB", (1.0, 1.0, 1.0, 1.0)
    ),
    "anisotropic": PBRSocketSpec(
        "anisotropic", "Anisotropic", ("Anisotropic",), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "anisotropic_rotation": PBRSocketSpec(
        "anisotropic_rotation", "Anisotropic Rotation", ("Anisotropic Rotation",), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "thin_film_thickness": PBRSocketSpec(
        "thin_film_thickness", "Thin Film Thickness", ("Thin Film Thickness",), "Non-Color", (0.0, 0.0, 0.0, 1.0)
    ),
    "thin_film_ior": PBRSocketSpec(
        "thin_film_ior", "Thin Film IOR", ("Thin Film IOR",), "Non-Color", (1.33, 1.33, 1.33, 1.0)
    ),
    "bump": PBRSocketSpec(
        "bump", "Bump Height", (), "Non-Color", (0.5, 0.5, 0.5, 1.0), "BUMP"
    ),
    "displacement": PBRSocketSpec(
        "displacement", "Displacement", (), "Non-Color", (0.0, 0.0, 0.0, 1.0), "DISPLACEMENT"
    ),
}

CYCLES_PASS_SPECS: Dict[str, Tuple[str, str, set[str]]] = {
    # key: (blender_bake_type, colorspace, pass_filter)
    "combined": ("COMBINED", "sRGB", {"DIRECT", "INDIRECT", "DIFFUSE", "GLOSSY", "TRANSMISSION", "EMIT"}),
    "diffuse_pass": ("DIFFUSE", "sRGB", {"DIRECT", "INDIRECT", "COLOR"}),
    "glossy_pass": ("GLOSSY", "sRGB", {"DIRECT", "INDIRECT", "COLOR"}),
    "transmission_pass": ("TRANSMISSION", "sRGB", {"DIRECT", "INDIRECT", "COLOR"}),
    "shadow": ("SHADOW", "Non-Color", set()),
    "environment": ("ENVIRONMENT", "Linear Rec.709", set()),
    "lightmap": ("DIFFUSE", "Linear Rec.709", {"DIRECT", "INDIRECT"}),
}

SRGB_MAP_KEYS = {
    "base_color", "specular_tint", "coat_tint", "emission",
    "sheen_tint", "material_id", "vertex_color", "combined",
    "diffuse_pass", "glossy_pass", "transmission_pass",
}


def get_eevee_engine_id() -> str:
    """Return the active EEVEE engine identifier (Blender 5.x uses BLENDER_EEVEE)."""
    import bpy
    return "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"


def material_uses_eevee_only_nodes(mat) -> bool:
    """Detect EEVEE-exclusive shader nodes (e.g. Shader to RGB)."""
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return False
    return any(n.type == "SHADERTORGB" for n in nt.nodes)


def _find_output_and_bsdf(mat):
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return None, None
    out_node = None
    for n in nt.nodes:
        if n.type == "OUTPUT_MATERIAL" and n.is_active_output:
            out_node = n
            break
    if out_node is None:
        for n in nt.nodes:
            if n.type == "OUTPUT_MATERIAL":
                out_node = n
                break
    bsdf = None
    if out_node and out_node.inputs["Surface"].is_linked:
        src_node = out_node.inputs["Surface"].links[0].from_node
        if src_node.type == "BSDF_PRINCIPLED":
            bsdf = src_node
    if bsdf is None:
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                bsdf = n
                break
    return out_node, bsdf


def _find_socket(node, names: Tuple[str, ...]):
    if node is None:
        return None
    for nm in names:
        if nm in node.inputs:
            return node.inputs[nm]
    return None


def _get_bump_height_socket(bsdf):
    if bsdf is None:
        return None
    normal_in = bsdf.inputs.get("Normal")
    if normal_in and normal_in.is_linked:
        node = normal_in.links[0].from_node
        if node.type == "BUMP" and "Height" in node.inputs:
            return node.inputs["Height"]
    return None


def _get_displacement_socket(out_node):
    if out_node is None:
        return None
    disp_in = out_node.inputs.get("Displacement")
    if disp_in and disp_in.is_linked:
        node = disp_in.links[0].from_node
        if node.type in ("DISPLACEMENT", "VECTOR_DISPLACEMENT") and "Height" in node.inputs:
            return node.inputs["Height"]
        return disp_in
    return None


def _snapshot_render_state(scene) -> dict:
    cycles = scene.cycles
    bake = scene.render.bake
    eevee = getattr(scene, "eevee", None)
    return {
        "engine": scene.render.engine,
        "cycles_device": cycles.device,
        "cycles_samples": cycles.samples,
        "cycles_denoising": cycles.use_denoising,
        "bake_use_selected_to_active": bake.use_selected_to_active,
        "bake_use_cage": bake.use_cage,
        "bake_cage_extrusion": bake.cage_extrusion,
        "bake_max_ray_distance": bake.max_ray_distance,
        "bake_margin": bake.margin,
        "bake_use_clear": bake.use_clear,
        "bake_pass_filter": set(bake.pass_filter),
        "view_transform": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
        "eevee_samples": getattr(eevee, "taa_render_samples", None) if eevee else None,
        "eevee_raytracing": getattr(eevee, "use_raytracing", None) if eevee else None,
    }


def _restore_render_state(scene, snap: dict) -> None:
    scene.render.engine = snap["engine"]
    scene.cycles.device = snap["cycles_device"]
    scene.cycles.samples = snap["cycles_samples"]
    scene.cycles.use_denoising = snap["cycles_denoising"]
    bake = scene.render.bake
    bake.use_selected_to_active = snap["bake_use_selected_to_active"]
    bake.use_cage = snap["bake_use_cage"]
    bake.cage_extrusion = snap["bake_cage_extrusion"]
    bake.max_ray_distance = snap["bake_max_ray_distance"]
    bake.margin = snap["bake_margin"]
    bake.use_clear = snap["bake_use_clear"]
    bake.pass_filter = snap["bake_pass_filter"]
    scene.view_settings.view_transform = snap["view_transform"]
    scene.view_settings.look = snap["look"]
    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        if snap["eevee_samples"] is not None:
            eevee.taa_render_samples = snap["eevee_samples"]
        if snap["eevee_raytracing"] is not None:
            eevee.use_raytracing = snap["eevee_raytracing"]


def _image_to_numpy(img) -> np.ndarray:
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    return arr.reshape((h, w, 4))


def _create_temp_target_image(name: str, w: int, h: int, colorspace: str, clear_rgba=(0.0, 0.0, 0.0, 0.0)):
    import bpy
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=True)
    img.colorspace_settings.name = colorspace
    buf = np.empty((h * w, 4), dtype=np.float32)
    buf[:] = clear_rgba
    img.pixels.foreach_set(buf.ravel())
    return img


def _collect_object_materials(objs: Sequence) -> List:
    mats = []
    seen = set()
    for obj in objs:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is not None and mat.name not in seen and getattr(mat, "node_tree", None) is not None:
                seen.add(mat.name)
                mats.append(mat)
    return mats


def _link_temp_emit_for_socket(mat, spec: PBRSocketSpec):
    """Temporarily route a Principled BSDF / Bump / Displacement socket to Material Output via Emission."""
    nt = mat.node_tree
    out_node, bsdf = _find_output_and_bsdf(mat)
    if out_node is None:
        return None

    orig_links = [(lk.from_socket, lk.to_socket) for lk in out_node.inputs["Surface"].links]
    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.name = "__bbake_tmp_emit__"

    linked_ok = False
    if spec.special_kind == "BUMP":
        src = _get_bump_height_socket(bsdf)
        if src is not None:
            if src.is_linked:
                nt.links.new(src.links[0].from_socket, emit_node.inputs["Color"])
            else:
                v = float(src.default_value)
                emit_node.inputs["Color"].default_value = (v, v, v, 1.0)
            linked_ok = True
    elif spec.special_kind == "DISPLACEMENT":
        src = _get_displacement_socket(out_node)
        if src is not None:
            if src.is_linked:
                nt.links.new(src.links[0].from_socket, emit_node.inputs["Color"])
            else:
                val = src.default_value
                if isinstance(val, (int, float)):
                    emit_node.inputs["Color"].default_value = (val, val, val, 1.0)
                else:
                    emit_node.inputs["Color"].default_value = (val[0], val[1], val[2], 1.0)
            linked_ok = True
    elif spec.special_kind == "EMIT_HDR":
        col_sock = _find_socket(bsdf, ("Emission Color", "Emission"))
        str_sock = _find_socket(bsdf, ("Emission Strength",))
        if col_sock is not None:
            if col_sock.is_linked:
                nt.links.new(col_sock.links[0].from_socket, emit_node.inputs["Color"])
            else:
                emit_node.inputs["Color"].default_value = tuple(col_sock.default_value)
            if str_sock is not None:
                if str_sock.is_linked:
                    nt.links.new(str_sock.links[0].from_socket, emit_node.inputs["Strength"])
                else:
                    emit_node.inputs["Strength"].default_value = float(str_sock.default_value)
            linked_ok = True
    else:
        sock = _find_socket(bsdf, spec.socket_names)
        if sock is not None:
            if sock.is_linked:
                nt.links.new(sock.links[0].from_socket, emit_node.inputs["Color"])
            else:
                val = sock.default_value
                if isinstance(val, (int, float)):
                    v = float(val)
                    emit_node.inputs["Color"].default_value = (v, v, v, 1.0)
                elif len(val) == 3:
                    emit_node.inputs["Color"].default_value = (float(val[0]), float(val[1]), float(val[2]), 1.0)
                else:
                    emit_node.inputs["Color"].default_value = tuple(float(x) for x in val[:4])
            linked_ok = True

    if not linked_ok:
        emit_node.inputs["Color"].default_value = spec.default_rgba

    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])
    return (nt, emit_node, out_node, orig_links)


def _restore_temp_emit(state) -> None:
    if state is None:
        return
    nt, emit_node, out_node, orig_links = state
    try:
        nt.nodes.remove(emit_node)
    except Exception:
        pass
    for from_s, to_s in orig_links:
        try:
            nt.links.new(from_s, to_s)
        except Exception:
            pass


def _attach_temp_bake_target(low_obj, image):
    """Add temporary Image Texture nodes referencing `image` as active on every material of `low_obj`."""
    saved = []
    for slot in low_obj.material_slots:
        mat = slot.material
        if mat is None or getattr(mat, "node_tree", None) is None:
            continue
        nt = mat.node_tree
        prev_active = nt.nodes.active
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "__bbake_tmp_target__"
        tex.image = image
        tex.select = True
        nt.nodes.active = tex
        saved.append((nt, tex, prev_active))
    if not saved:
        import bpy
        mat = bpy.data.materials.new("__bbake_tmp_mat__")
        nt = mat.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.select = True
        nt.nodes.active = tex
        low_obj.data.materials.append(mat)
        saved.append((nt, tex, None, mat))
    return saved


def _detach_temp_bake_target(low_obj, saved) -> None:
    import bpy
    for entry in saved:
        if len(entry) == 4:
            nt, tex, _prev, mat = entry
            try:
                low_obj.data.materials.pop(index=len(low_obj.data.materials) - 1)
                bpy.data.materials.remove(mat)
            except Exception:
                pass
        else:
            nt, tex, prev_active = entry
            try:
                nt.nodes.remove(tex)
                nt.nodes.active = prev_active
            except Exception:
                pass


def bake_blender_shader_maps(
    context,
    low_obj,
    high_objs: Sequence,
    requested_pbr_keys: Sequence[str],
    requested_cycles_passes: Sequence[str],
    width: int,
    height: int,
    props,
    bake_aov_names: Sequence[str] = (),
    bake_active_node_socket: Optional[Tuple[str, int]] = None,
) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray], List[str]]:
    """Bake PBR Principled BSDF maps, Cycles lighting passes, AOVs, and active node outputs.

    Works seamlessly whether the user's scene uses **EEVEE (`BLENDER_EEVEE`)** or **Cycles (`CYCLES`)**.
    Restores the original engine, materials, links, and selection state unconditionally.
    Returns: (maps_dict, coverage_mask_u8_hw, warnings_list)
    """
    import bpy

    scene = context.scene
    warnings: List[str] = []
    if not requested_pbr_keys and not requested_cycles_passes and not bake_aov_names and not bake_active_node_socket:
        return {}, None, warnings

    snap = _snapshot_render_state(scene)
    orig_sel = list(context.selected_objects)
    orig_active = context.view_layer.objects.active
    s2a = len(high_objs) > 0
    src_objs = list(high_objs) if s2a else [low_obj]
    src_mats = _collect_object_materials(src_objs)

    # Warn honestly if EEVEE-exclusive Shader-to-RGB nodes exist
    eevee_id = get_eevee_engine_id()
    if any(material_uses_eevee_only_nodes(m) for m in src_mats):
        warnings.append(
            "Detected Shader-to-RGB node (EEVEE-only): direct Principled BSDF sockets bake normally, "
            "while Cycles Emit cannot evaluate Shader-to-RGB shading directly."
        )

    aa = int(props.aa_factor)
    rw = width * aa
    rh = height * aa

    results: Dict[str, np.ndarray] = {}
    coverage_mask: Optional[np.ndarray] = None

    try:
        # Blender 5.3 bake API executes via Cycles; EEVEE scenes switch temporarily and restore cleanly in finally.
        scene.render.engine = "CYCLES"
        scene.cycles.device = props.cycles_device
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"

        bake = scene.render.bake
        bake.use_selected_to_active = s2a
        bake.use_cage = s2a
        bake.cage_extrusion = float(props.cage_offset)
        bake.max_ray_distance = float(props.max_ray_distance)
        bake.margin = 0  # Handled by Bbake C++26 JFA batch dilation!
        bake.use_clear = True

        # Select source(s) + active low target
        for o in context.selected_objects:
            o.select_set(False)
        for o in src_objs:
            o.select_set(True)
        low_obj.select_set(True)
        context.view_layer.objects.active = low_obj

        def _exec_bake(bake_type: str, key: str, colorspace: str, samples: int, pass_filter=None):
            nonlocal coverage_mask
            scene.cycles.samples = max(1, samples)
            if pass_filter is not None:
                bake.pass_filter = pass_filter
            tmp_img = _create_temp_target_image(f"__bbake_tmp_{key}__", rw, rh, colorspace)
            saved_tgt = _attach_temp_bake_target(low_obj, tmp_img)
            try:
                with context.temp_override(active_object=low_obj, object=low_obj):
                    bpy.ops.object.bake(type=bake_type)
                arr = _image_to_numpy(tmp_img)
                if coverage_mask is None:
                    coverage_mask = (arr[:, :, 3] > 0.5).astype(np.uint8)
                results[key] = arr
            finally:
                _detach_temp_bake_target(low_obj, saved_tgt)
                bpy.data.images.remove(tmp_img)

        # 1. Principled BSDF / PBR Socket Maps (1-sample EMIT prevents Metallic=1.0 black bake!)
        for key in requested_pbr_keys:
            spec = PBR_SOCKET_SPECS.get(key)
            if spec is None:
                continue
            saved_links = [_link_temp_emit_for_socket(m, spec) for m in src_mats]
            try:
                _exec_bake("EMIT", key, spec.colorspace, samples=1)
            finally:
                for st in saved_links:
                    _restore_temp_emit(st)

        # 2. Cycles Native Lighting / Lightmap Passes
        for key in requested_cycles_passes:
            spec = CYCLES_PASS_SPECS.get(key)
            if spec is None:
                continue
            btype, cs, pfilter = spec
            p_samples = max(1, int(props.cycles_bake_samples))
            _exec_bake(btype, key, cs, samples=p_samples, pass_filter=pfilter or None)

        # 3. View Layer Shader AOVs
        for aov_name in bake_aov_names:
            saved_links = []
            for m in src_mats:
                nt = m.node_tree
                out_node, _ = _find_output_and_bsdf(m)
                if out_node is None:
                    continue
                aov_node = next(
                    (n for n in nt.nodes if n.type == "OUTPUT_AOV" and n.aov_name == aov_name), None
                )
                if aov_node is None:
                    continue
                orig_links = [(lk.from_socket, lk.to_socket) for lk in out_node.inputs["Surface"].links]
                emit = nt.nodes.new("ShaderNodeEmission")
                if aov_node.inputs["Color"].is_linked:
                    nt.links.new(aov_node.inputs["Color"].links[0].from_socket, emit.inputs["Color"])
                elif aov_node.inputs["Value"].is_linked:
                    nt.links.new(aov_node.inputs["Value"].links[0].from_socket, emit.inputs["Color"])
                else:
                    c = aov_node.inputs["Color"].default_value
                    emit.inputs["Color"].default_value = tuple(c)
                nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
                saved_links.append((nt, emit, out_node, orig_links))
            try:
                if saved_links:
                    _exec_bake("EMIT", f"aov_{aov_name}", "Non-Color", samples=1)
            finally:
                for st in saved_links:
                    _restore_temp_emit(st)

        # 4. Active Node Socket Output Bake
        if bake_active_node_socket is not None:
            node_name, sock_idx = bake_active_node_socket
            saved_links = []
            for m in src_mats:
                nt = m.node_tree
                out_node, _ = _find_output_and_bsdf(m)
                node = nt.nodes.get(node_name)
                if out_node is None or node is None or sock_idx >= len(node.outputs):
                    continue
                orig_links = [(lk.from_socket, lk.to_socket) for lk in out_node.inputs["Surface"].links]
                emit = nt.nodes.new("ShaderNodeEmission")
                nt.links.new(node.outputs[sock_idx], emit.inputs["Color"])
                nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
                saved_links.append((nt, emit, out_node, orig_links))
            try:
                if saved_links:
                    _exec_bake("EMIT", "node_output", "Non-Color", samples=1)
            finally:
                for st in saved_links:
                    _restore_temp_emit(st)

    finally:
        _restore_render_state(scene, snap)
        for o in context.selected_objects:
            o.select_set(False)
        for o in orig_sel:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if orig_active is not None and orig_active.name in bpy.data.objects:
            context.view_layer.objects.active = orig_active

    # If user requested EEVEE mode, ensure scene explicitly stays on BLENDER_EEVEE
    if props.render_engine_mode == "EEVEE":
        scene.render.engine = eevee_id

    return results, coverage_mask, warnings
