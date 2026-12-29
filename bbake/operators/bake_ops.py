"""Non-blocking modal bake operator with thread-safe C++26 GIL-released execution."""

from __future__ import annotations

import threading
import time
from typing import List, Tuple

import bpy
from bpy.types import Operator

from ..core.bridge import (
    build_settings_from_props,
    mesh_to_soa,
    numpy_to_blender_image,
    require_native,
)
from ..core.presets import CHANNEL_PACK_PRESETS

_ACTIVE_PROGRESS = None
_ACTIVE_CANCEL_REQUESTED = False


class _BakeWorkerState:
    def __init__(self, jobs: List[Tuple[str, object, object, object, object]]):
        self.jobs = jobs  # (set_name, high_soa, low_soa, settings, progress)
        self.results = []
        self.errors: List[str] = []
        self.current_index = 0
        self.done = False
        self.start_time = time.perf_counter()
        self.thread: threading.Thread | None = None

    def run(self) -> None:
        native = require_native()
        try:
            for idx, (set_name, high_soa, low_soa, settings, progress) in enumerate(self.jobs):
                if _ACTIVE_CANCEL_REQUESTED:
                    progress.cancel()
                    break
                self.current_index = idx
                res = native.bake_set(high_soa, low_soa, settings, progress)
                self.results.append((set_name, settings, res))
        except Exception as exc:
            self.errors.append(str(exc))
        finally:
            self.done = True


class BBAKE_OT_bake_all(Operator):
    bl_idname = "bbake.bake_all"
    bl_label = "Bake All Sets"
    bl_description = "Run non-blocking fused C++26 multi-map bake across all enabled Bake Sets"

    _timer = None
    _state: _BakeWorkerState | None = None

    def execute(self, context):
        global _ACTIVE_PROGRESS, _ACTIVE_CANCEL_REQUESTED
        props = context.scene.bbake
        native = require_native()

        enabled_sets = [s for s in props.bake_sets if s.enabled and s.low_objects and s.high_objects]
        if not enabled_sets:
            self.report({"WARNING"}, "No enabled Bake Sets with both High and Low objects.")
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(props.output_dir) if props.output_dir else ""
        depsgraph = context.evaluated_depsgraph_get()

        # Gather meshes on the main thread (zero-copy foreach_get -> NumPy -> C++ SoA)
        jobs = []
        for bs in enabled_sets:
            low_obj = bs.low_objects[0].obj
            high_obj = bs.high_objects[0].obj
            if low_obj is None or high_obj is None:
                continue
            low_soa = mesh_to_soa(low_obj, depsgraph=depsgraph)
            high_soa = mesh_to_soa(high_obj, depsgraph=depsgraph)
            settings = build_settings_from_props(props, output_dir=out_dir, prefix=bs.name)
            if bs.cage_offset_override >= 0.0:
                settings.cage_offset = float(bs.cage_offset_override)
            if bs.max_ray_override >= 0.0:
                settings.max_ray_distance = float(bs.max_ray_override)
            prog = native.ProgressState()
            jobs.append((bs.name, high_soa, low_soa, settings, prog))

        if not jobs:
            self.report({"WARNING"}, "All enabled Bake Sets were missing object references.")
            return {"CANCELLED"}

        _ACTIVE_CANCEL_REQUESTED = False
        _ACTIVE_PROGRESS = jobs[0][4]
        self._state = _BakeWorkerState(jobs)
        props.is_baking = True
        props.progress_frac = 0.0
        props.progress_stage = "Launching C++26 worker..."
        props.progress_detail = ""

        # Spawn background thread (C++ releases GIL during Embree 4 / TBB execution!)
        self._state.thread = threading.Thread(target=self._state.run, daemon=True)
        self._state.thread.start()

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.05, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        global _ACTIVE_PROGRESS
        if event.type != "TIMER" or self._state is None:
            return {"PASS_THROUGH"}

        props = context.scene.bbake
        st = self._state
        idx = min(st.current_index, len(st.jobs) - 1)
        prog = st.jobs[idx][4]
        _ACTIVE_PROGRESS = prog

        total_sets = len(st.jobs)
        set_frac = prog.fraction()
        overall = (idx + set_frac) / float(total_sets)
        elapsed = time.perf_counter() - st.start_time

        props.progress_frac = overall
        props.progress_stage = f"[{idx + 1}/{total_sets}] {st.jobs[idx][0]} — {prog.stage_name}"
        props.progress_detail = (
            f"Tile {prog.completed_tiles()}/{prog.total_tiles()} | {elapsed:.2f}s | "
            f"{prog.total_rays():,} rays"
        )

        # Trigger UI redraw so progress bar animates smoothly
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()

        if not st.done:
            return {"PASS_THROUGH"}

        # Finished! Join worker thread and load images on main thread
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

        loaded_count = 0
        native = require_native()
        if props.load_into_blender:
            for set_name, _cfg, res in st.results:
                maps = res.get("maps", {})
                for key, arr in maps.items():
                    if arr is None:
                        continue
                    cs = "sRGB" if key in ("material_id", "vertex_color") else "Non-Color"
                    numpy_to_blender_image(f"{set_name}_{key}", arr, colorspace=cs)
                    loaded_count += 1

                # Optional SIMD channel pack preset (ORM / Unity Mask)
                cp_key = props.channel_pack_preset
                if cp_key in CHANNEL_PACK_PRESETS and maps:
                    cp = CHANNEL_PACK_PRESETS[cp_key]
                    spec = native.ChannelPackSpec()
                    spec.name = cp["name"]
                    spec.r_source = cp["r"]
                    spec.g_source = cp["g"]
                    spec.b_source = cp["b"]
                    spec.a_source = cp["a"]
                    packed = native.pack_channels(
                        maps, spec, int(props.resolution_x), int(props.resolution_y)
                    )
                    numpy_to_blender_image(f"{set_name}_{cp['name']}", packed, colorspace="Non-Color")
                    loaded_count += 1

        props.progress_frac = 1.0
        total_ms = sum(r[2].get("total_ms", 0.0) for r in st.results)
        props.progress_stage = "Cancelled" if _ACTIVE_CANCEL_REQUESTED else "Complete"
        props.progress_detail = f"{len(st.results)} set(s), {loaded_count} map(s) in {total_ms:.1f} ms"
        self.report({"INFO"}, f"Bbake finished: {props.progress_detail}")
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
