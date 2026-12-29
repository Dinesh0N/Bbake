"""Interactive C++26 cage offset preview operator using non-destructive wireframe overlay."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.bridge import mesh_to_soa, require_native

_PREVIEW_OBJ_NAME = "__Bbake_Cage_Preview__"


def refresh_cage_preview(context) -> None:
    props = context.scene.bbake
    old = bpy.data.objects.get(_PREVIEW_OBJ_NAME)
    if old is not None:
        me = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)

    if not props.cage_preview_active:
        return

    if not (0 <= props.bake_sets_index < len(props.bake_sets)):
        return
    bs = props.bake_sets[props.bake_sets_index]
    if not bs.low_objects or bs.low_objects[0].obj is None:
        return

    native = require_native()
    low_obj = bs.low_objects[0].obj
    depsgraph = context.evaluated_depsgraph_get()
    low_soa = mesh_to_soa(low_obj, depsgraph=depsgraph)
    mode = native.CageMode.HardGeometric if props.cage_mode == "HARD" else native.CageMode.SmoothAveraged
    offset = bs.cage_offset_override if bs.cage_offset_override >= 0.0 else props.cage_offset

    cage_verts = native.compute_cage_positions(low_soa, float(offset), mode)

    # Extract face index list from low-poly mesh copy
    src_mesh = low_obj.to_mesh()
    try:
        src_mesh.calc_loop_triangles()
        faces = [tuple(t.vertices) for t in src_mesh.loop_triangles]
    finally:
        low_obj.to_mesh_clear()

    preview_mesh = bpy.data.meshes.new(_PREVIEW_OBJ_NAME)
    preview_mesh.from_pydata(cage_verts.tolist(), [], faces)
    preview_mesh.update()

    preview_obj = bpy.data.objects.new(_PREVIEW_OBJ_NAME, preview_mesh)
    preview_obj.display_type = "WIRE"
    preview_obj.color = (0.15, 0.85, 1.0, 0.8)
    preview_obj.hide_select = True
    preview_obj.hide_render = True
    context.scene.collection.objects.link(preview_obj)


class BBAKE_OT_toggle_cage_preview(Operator):
    bl_idname = "bbake.toggle_cage_preview"
    bl_label = "Preview Cage"
    bl_description = "Toggle live non-destructive C++26 wireframe cage preview"

    def execute(self, context):
        props = context.scene.bbake
        props.cage_preview_active = not props.cage_preview_active
        refresh_cage_preview(context)
        return {"FINISHED"}


_CLASSES = (BBAKE_OT_toggle_cage_preview,)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
