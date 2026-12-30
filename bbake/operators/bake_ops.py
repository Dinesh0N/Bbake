"""Non-blocking hybrid C++26 + EEVEE/Cycles modal bake operator for Blender 5.3."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Tuple

import bpy
import numpy as np
from bpy.types import Operator

from ..core.bridge import (
    build_settings_from_props,
    detect_udim_tiles,
    get_image_format_enum,
    merge_meshes_soa,
    mesh_to_soa,
    numpy_to_blender_image,
    require_native,
)
from ..core.presets import CHANNEL_PACK_PRESETS
from ..core.shader_baker import SRGB_MAP_KEYS, bake_blender_shader_maps

_ACTIVE_PROGRESS = None
_ACTIVE_CANCEL_REQUESTED = False

_PBR_PROP_TO_KEY = (
    ("bake_base_color", "base_color"),
    ("bake_metallic", "metallic"),
    ("bake_roughness", "roughness"),
    ("bake_specular", "specular"),
    ("bake_specular_tint", "specular_tint"),
    ("bake_transmission", "transmission"),
    ("bake_ior", "ior"),
    ("bake_coat_weight", "coat_weight"),
    ("bake_coat_roughness", "coat_roughness"),
    ("bake_coat_ior", "coat_ior"),
    ("bake_coat_tint", "coat_tint"),
    ("bake_coat_normal", "coat_normal"),
    ("bake_alpha", "alpha"),
    ("bake_emission", "emission"),
    ("bake_emission_strength", "emission_strength"),
    ("bake_emission_hdr", "emission_hdr"),
    ("bake_sss_weight", "sss_weight"),
    ("bake_sss_scale", "sss_scale"),
    ("bake_sss_radius", "sss_radius"),
    ("bake_sheen_weight", "sheen_weight"),
    ("bake_sheen_roughness", "sheen_roughness"),
    ("bake_sheen_tint", "sheen_tint"),
    ("bake_anisotropic", "anisotropic"),
    ("bake_anisotropic_rotation", "anisotropic_rotation"),
    ("bake_thin_film_thickness", "thin_film_thickness"),
    ("bake_thin_film_ior", "thin_film_ior"),
    ("bake_bump", "bump"),
    ("bake_displacement", "displacement"),
)

_CYCLES_PASS_PROP_TO_KEY = (
    ("bake_pass_combined", "combined"),
    ("bake_pass_diffuse", "diffuse_pass"),
    ("bake_pass_glossy", "glossy_pass"),
    ("bake_pass_transmission", "transmission_pass"),
    ("bake_pass_shadow", "shadow"),
    ("bake_pass_environment", "environment"),
    ("bake_pass_lightmap", "lightmap"),
)


def _requested_pbr_keys(props) -> List[str]:
    if props.render_engine_mode == "NATIVE_ONLY":
        return []
    return [key for prop, key in _PBR_PROP_TO_KEY if getattr(props, prop, False)]


def _requested_cycles_passes(props) -> List[str]:
    if props.render_engine_mode == "NATIVE_ONLY":
        return []
    return [key for prop, key in _CYCLES_PASS_PROP_TO_KEY if getattr(props, prop, False)]


def _build_pack_spec(native, props):
    cp_key = props.channel_pack_preset
    if cp_key == "NONE":
        return None
    spec = native.ChannelPackSpec()
    if cp_key == "CUSTOM":
        spec.name = props.cp_name or "PackedTex"
        spec.r_source = props.cp_r
        spec.g_source = props.cp_g
        spec.b_source = props.cp_b
        spec.a_source = props.cp_a
        spec.invert_r = bool(props.cp_inv_r)
        spec.invert_g = bool(props.cp_inv_g)
        spec.invert_b = bool(props.cp_inv_b)
        spec.invert_a = bool(props.cp_inv_a)
        spec.default_r = float(props.cp_def_r)
        spec.default_g = float(props.cp_def_g)
        spec.default_b = float(props.cp_def_b)
        spec.default_a = float(props.cp_def_a)
        return spec
    if cp_key in CHANNEL_PACK_PRESETS:
        cp = CHANNEL_PACK_PRESETS[cp_key]
        spec.name = cp["name"]
        spec.r_source = cp["r"]
        spec.g_source = cp["g"]
        spec.b_source = cp["b"]
        spec.a_source = cp["a"]
        spec.invert_r = bool(cp.get("inv_r", False))
        spec.invert_g = bool(cp.get("inv_g", False))
        spec.invert_b = bool(cp.get("inv_b", False))
        spec.invert_a = bool(cp.get("inv_a", False))
        return spec
    return None


class _BakeWorkerState:
    def __init__(self, jobs: List[Tuple[str, int, object, object, object, object]]):
        # (set_name, udim, high_soa, low_soa, settings, progress)
        self.jobs = jobs
        self.results = []
        self.errors: List[str] = []
        self.current_index = 0
        self.done = False
        self.start_time = time.perf_counter()
        self.thread: threading.Thread | None = None

    def run(self) -> None:
        native = require_native()
        try:
            for idx, (set_name, udim, high_soa, low_soa, settings, progress) in enumerate(self.jobs):
                if _ACTIVE_CANCEL_REQUESTED:
                    progress.cancel()
                    break
                self.current_index = idx
                res = native.bake_set(high_soa, low_soa, settings, progress)
                self.results.append((set_name, udim, settings, res))
        except Exception as exc:
            self.errors.append(str(exc))
        finally:
            self.done = True


class BBAKE_OT_bake_all(Operator):
    bl_idname = "bbake.bake_all"
    bl_label = "Bake All Sets"
    bl_description = "Run non-blocking fused C++26 + EEVEE/Cycles multi-map bake across all enabled Bake Sets"

    _timer = None
    _state: _BakeWorkerState | None = None
    _shader_maps: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    _warnings: List[str] = []

    def execute(self, context):
        global _ACTIVE_PROGRESS, _ACTIVE_CANCEL_REQUESTED
        props = context.scene.bbake
        native = require_native()

        enabled_sets = [s for s in props.bake_sets if s.enabled and s.low_objects]
        if not enabled_sets:
            self.report({"WARNING"}, "No enabled Bake Sets with a target Low-Poly object.")
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(props.output_dir) if props.output_dir else ""
        depsgraph = context.evaluated_depsgraph_get()
        pbr_keys = _requested_pbr_keys(props)
        pass_keys = _requested_cycles_passes(props)
        aov_names = [a.name for a in props.aov_items if a.enabled] if props.render_engine_mode != "NATIVE_ONLY" else []

        active_node_sock = None
        if props.bake_active_node and props.render_engine_mode != "NATIVE_ONLY":
            node = getattr(context, "active_node", None)
            if node is not None and len(node.outputs) > props.active_node_socket_index:
                active_node_sock = (node.name, int(props.active_node_socket_index))

        self._shader_maps = {}
        self._warnings = []
        jobs = []

        w = int(props.resolution_x)
        h = int(props.resolution_y)
        aa = int(props.aa_factor)
        pad = int(props.padding_px)

        for bs in enabled_sets:
            low_obj = bs.low_objects[0].obj
            if low_obj is None:
                continue
            high_objs = [ho.obj for ho in bs.high_objects if ho.obj is not None]
            udims = detect_udim_tiles(low_obj) if props.auto_udim else [1001]

            # Build native C++26 Embree 4 bake jobs (supports S2A multi-high AND self-bake!)
            low_soa = mesh_to_soa(low_obj, depsgraph=depsgraph)
            high_soa = merge_meshes_soa(high_objs, depsgraph=depsgraph) if high_objs else low_soa

            for udim in udims:
                settings = build_settings_from_props(props, output_dir=out_dir, prefix=bs.name, udim_tile=udim)
                if bs.cage_offset_override >= 0.0:
                    settings.cage_offset = float(bs.cage_offset_override)
                if bs.max_ray_override >= 0.0:
                    settings.max_ray_distance = float(bs.max_ray_override)
                if settings.map_mask != 0:
                    prog = native.ProgressState()
                    jobs.append((bs.name, udim, high_soa, low_soa, settings, prog))

            # EEVEE & Cycles shader/PBR/pass/AOV/node maps (must execute on main thread via bpy)
            if pbr_keys or pass_keys or aov_names or active_node_sock:
                props.progress_stage = f"Shader Bake ({bs.name})..."
                s_maps, s_mask, warns = bake_blender_shader_maps(
                    context=context,
                    low_obj=low_obj,
                    high_objs=high_objs,
                    requested_pbr_keys=pbr_keys,
                    requested_cycles_passes=pass_keys,
                    width=w,
                    height=h,
                    props=props,
                    bake_aov_names=aov_names,
                    bake_active_node_socket=active_node_sock,
                )
                self._warnings.extend(warns)

                # Route EEVEE/Cycles buffers through C++26 SSAA downsample & shared Voronoi JFA padding!
                if aa > 1 and s_maps:
                    for k in list(s_maps.keys()):
                        s_maps[k] = native.downsample_box(s_maps[k], aa)
                    if s_mask is not None:
                        s_mask = s_mask[::aa, ::aa].astype(np.uint8)
                if pad > 0 and s_maps and s_mask is not None:
                    s_maps = native.jfa_dilate_batch(s_maps, s_mask, pad)

                # SIMD Roughness -> Glossiness & Coat Roughness -> Coat Glossiness
                if props.roughness_to_gloss and "roughness" in s_maps:
                    s_maps["glossiness"] = native.invert_map(s_maps["roughness"])
                if props.coat_roughness_to_gloss and "coat_roughness" in s_maps:
                    s_maps["coat_glossiness"] = native.invert_map(s_maps["coat_roughness"])

                self._shader_maps[(bs.name, udims[0])] = s_maps

        if not jobs and not self._shader_maps:
            self.report({"WARNING"}, "No maps selected to bake.")
            return {"CANCELLED"}

        # If only EEVEE/Cycles shader maps were requested (no C++26 raytrace jobs), finalize right away
        if not jobs:
            self._finalize_outputs(context, [])
            return {"FINISHED"}

        _ACTIVE_CANCEL_REQUESTED = False
        _ACTIVE_PROGRESS = jobs[0][5]
        self._state = _BakeWorkerState(jobs)
        props.is_baking = True
        props.progress_frac = 0.0
        props.progress_stage = "Launching C++26 worker..."
        props.progress_detail = ""

        self._state.thread = threading.Thread(target=self._state.run, daemon=True)
        self._state.thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _finalize_outputs(self, context, native_results) -> None:
        props = context.scene.bbake
        native = require_native()
        out_dir = bpy.path.abspath(props.output_dir) if props.output_dir else ""
        w = int(props.resolution_x)
        h = int(props.resolution_y)
        fmt_enum = get_image_format_enum(props)
        pack_spec = _build_pack_spec(native, props)

        # Group all baked maps per (set_name, udim)
        combined: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
        for key, s_maps in self._shader_maps.items():
            combined.setdefault(key, {}).update(s_maps)
        for set_name, udim, _cfg, res in native_results:
            combined.setdefault((set_name, udim), {}).update(res.get("maps", {}))

        loaded_count = 0
        for (set_name, udim), maps in combined.items():
            if not maps:
                continue

            # SIMD Diffuse * AO multiply (works seamlessly on EEVEE/Cycles Base Color + Embree 4 AO!)
            if props.multiply_ao_into_diffuse and "base_color" in maps and "ao" in maps:
                maps["base_color"] = native.multiply_ao(
                    maps["base_color"], maps["ao"], float(props.ao_multiply_strength)
                )

            # SIMD Channel Packing (ORM, Unity Mask, Coat, Trans/Spec, ACT, Custom R/G/B/A)
            if pack_spec is not None:
                packed = native.pack_channels(maps, pack_spec, w, h)
                maps[pack_spec.name] = packed

            udim_sfx = f".{udim}" if udim != 1001 else ""

            if props.load_into_blender:
                for key, arr in maps.items():
                    if arr is None:
                        continue
                    cs = "sRGB" if key in SRGB_MAP_KEYS else "Non-Color"
                    numpy_to_blender_image(f"{set_name}_{key}{udim_sfx}", arr, colorspace=cs)
                    loaded_count += 1

            # Async disk save for shader/packed maps (native maps already saved inside C++26 BakeEngine)
            if out_dir:
                s_only = self._shader_maps.get((set_name, udim), {})
                extra_save = {k: maps[k] for k in s_only if k in maps}
                if pack_spec is not None and pack_spec.name in maps:
                    extra_save[pack_spec.name] = maps[pack_spec.name]
                if "glossiness" in maps:
                    extra_save["glossiness"] = maps["glossiness"]
                if "coat_glossiness" in maps:
                    extra_save["coat_glossiness"] = maps["coat_glossiness"]
                if props.multiply_ao_into_diffuse and "base_color" in maps:
                    extra_save["base_color"] = maps["base_color"]
                if extra_save:
                    native.save_images_async(
                        extra_save, out_dir, set_name, fmt_enum, udim, sorted(SRGB_MAP_KEYS)
                    )

        total_ms = sum(r[3].get("total_ms", 0.0) for r in native_results)
        props.progress_frac = 1.0
        props.progress_stage = "Cancelled" if _ACTIVE_CANCEL_REQUESTED else "Complete"
        props.progress_detail = f"{len(combined)} tile(s), {loaded_count} map(s) ({total_ms:.1f} ms C++26)"
        for msg in set(self._warnings):
            self.report({"WARNING"}, msg)
        self.report({"INFO"}, f"Bbake finished: {props.progress_detail}")

    def modal(self, context, event):
        global _ACTIVE_PROGRESS
        if event.type != "TIMER" or self._state is None:
            return {"PASS_THROUGH"}

        props = context.scene.bbake
        st = self._state
        idx = min(st.current_index, len(st.jobs) - 1)
        prog = st.jobs[idx][5]
        _ACTIVE_PROGRESS = prog

        total_jobs = len(st.jobs)
        overall = (idx + prog.fraction()) / float(total_jobs)
        elapsed = time.perf_counter() - st.start_time

        props.progress_frac = overall
        props.progress_stage = f"[{idx + 1}/{total_jobs}] {st.jobs[idx][0]} — {prog.stage_name}"
        props.progress_detail = (
            f"Tile {prog.completed_tiles()}/{prog.total_tiles()} | {elapsed:.2f}s | "
            f"{prog.total_rays():,} rays"
        )

        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()

        if not st.done:
            return {"PASS_THROUGH"}

        context.window_manager.event_timer_remove(self._timer)
        if st.thread is not None:
            st.thread.join(timeout=2.0)

        props.is_baking = False
        _ACTIVE_PROGRESS = None

        if st.errors:
            props.progress_stage = "Error"
            props.progress_detail = st.errors[0]
            self.report({"ERROR"}, st.errors[0])
            return {"CANCELLED"}

        self._finalize_outputs(context, st.results)
        return {"FINISHED"}


class BBAKE_OT_cancel_bake(Operator):
    bl_idname = "bbake.cancel_bake"
    bl_label = "Cancel"
    bl_description = "Cooperatively cancel the running C++26 bake"

    def execute(self, context):
        global _ACTIVE_CANCEL_REQUESTED
        _ACTIVE_CANCEL_REQUESTED = True
        if _ACTIVE_PROGRESS is not None:
            _ACTIVE_PROGRESS.cancel()
        context.scene.bbake.progress_stage = "Cancelling..."
        return {"FINISHED"}


_CLASSES = (BBAKE_OT_bake_all, BBAKE_OT_cancel_bake)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
