"""Auto-match (_high/_low & spatial), Bake Set CRUD, and Batch Queue operators."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.matcher import match_by_name, match_by_proximity


def _populate_set(bs, name: str, low_names, high_names, scene) -> None:
    bs.name = name
    bs.enabled = True
    bs.low_objects.clear()
    bs.high_objects.clear()
    for ln in low_names:
        item = bs.low_objects.add()
        item.name = ln
        item.obj = scene.objects.get(ln)
    for hn in high_names:
        item = bs.high_objects.add()
        item.name = hn
        item.obj = scene.objects.get(hn)
    bs.low_summary = f"L:{len(low_names)}"
    bs.high_summary = f"H:{len(high_names)}"


class BBAKE_OT_auto_match_name(Operator):
    bl_idname = "bbake.auto_match_name"
    bl_label = "Auto-Match (_high/_low)"
    bl_description = "Automatically pair scene meshes into Bake Sets using _high/_low suffixes"

    def execute(self, context):
        props = context.scene.bbake
        matches = match_by_name(context.scene.objects, props.high_suffix, props.low_suffix)
        if not matches:
            self.report({"WARNING"}, f"No pairs matched '{props.high_suffix}' / '{props.low_suffix}'.")
            return {"CANCELLED"}
        props.bake_sets.clear()
        for m in matches:
            bs = props.bake_sets.add()
            _populate_set(bs, m.name, m.low_names, m.high_names, context.scene)
        props.bake_sets_index = 0
        self.report({"INFO"}, f"Matched {len(matches)} Bake Set(s).")
        return {"FINISHED"}


class BBAKE_OT_auto_match_spatial(Operator):
    bl_idname = "bbake.auto_match_spatial"
    bl_label = "Spatial Match"
    bl_description = "Match selected high-poly meshes to active low-poly mesh by bounding-box proximity"

    def execute(self, context):
        props = context.scene.bbake
        active = context.active_object
        selected = [o for o in context.selected_objects if o.type == "MESH" and o != active]
        if active is None or active.type != "MESH" or not selected:
            self.report({"WARNING"}, "Select high-poly mesh(es) and make the low-poly mesh active.")
            return {"CANCELLED"}
        matches = match_by_proximity(selected, [active])
        for m in matches:
            bs = props.bake_sets.add()
            _populate_set(bs, m.name, m.low_names, m.high_names, context.scene)
        props.bake_sets_index = len(props.bake_sets) - 1
        return {"FINISHED"}


class BBAKE_OT_add_set_from_selection(Operator):
    bl_idname = "bbake.add_set_from_selection"
    bl_label = "+ Add Set"
    bl_description = "Create a Bake Set from current selection (active = Low, others = High)"

    def execute(self, context):
        props = context.scene.bbake
        active = context.active_object
        others = [o.name for o in context.selected_objects if o.type == "MESH" and o != active]
        if active is None or active.type != "MESH" or not others:
            self.report({"WARNING"}, "Select high-poly source(s) and an active low-poly target.")
            return {"CANCELLED"}
        bs = props.bake_sets.add()
        _populate_set(bs, active.name, [active.name], others, context.scene)
        props.bake_sets_index = len(props.bake_sets) - 1
        return {"FINISHED"}


class BBAKE_OT_remove_set(Operator):
    bl_idname = "bbake.remove_set"
    bl_label = "Remove Set"

    def execute(self, context):
        props = context.scene.bbake
        if 0 <= props.bake_sets_index < len(props.bake_sets):
            props.bake_sets.remove(props.bake_sets_index)
            props.bake_sets_index = max(0, props.bake_sets_index - 1)
        return {"FINISHED"}


class BBAKE_OT_queue_add(Operator):
    bl_idname = "bbake.queue_add"
    bl_label = "+ Add to Queue"

    def execute(self, context):
        props = context.scene.bbake
        map_count = sum(
            1 for f in (
                "bake_normal_ts", "bake_normal_ws", "bake_ao", "bake_bent_normal",
                "bake_curvature", "bake_thickness", "bake_height",
                "bake_material_id", "bake_vertex_col", "bake_uv_transfer",
            ) if getattr(props, f, False)
        )
        for bs in props.bake_sets:
            if not bs.enabled:
                continue
            qi = props.bake_queue.add()
            qi.set_name = bs.name
            qi.resolution = f"{props.resolution_x}x{props.resolution_y}"
            qi.map_count = map_count
            qi.status = "Pending"
        return {"FINISHED"}


class BBAKE_OT_queue_clear(Operator):
    bl_idname = "bbake.queue_clear"
    bl_label = "Clear Queue"

    def execute(self, context):
        context.scene.bbake.bake_queue.clear()
        context.scene.bbake.bake_queue_index = 0
        return {"FINISHED"}


_CLASSES = (
    BBAKE_OT_auto_match_name,
    BBAKE_OT_auto_match_spatial,
    BBAKE_OT_add_set_from_selection,
    BBAKE_OT_remove_set,
    BBAKE_OT_queue_add,
    BBAKE_OT_queue_clear,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
