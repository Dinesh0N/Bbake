"""UILists for Bbake Bake Sets, Batch Bake Queue, and Shader AOVs."""

from __future__ import annotations

import bpy
from bpy.types import UIList


class BBAKE_UL_bake_sets(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="MESH_CUBE")
        row.label(text=item.high_summary)
        row.label(text=item.low_summary)
        row.prop(item, "enabled", text="")


class BBAKE_UL_bake_queue(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.set_name, icon="RENDER_RESULT")
        row.label(text=item.resolution)
        row.label(text=f"{item.map_count}m")
        row.label(text=item.status)


class BBAKE_UL_aovs(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="")
        row.label(text=item.name, icon="NODETREE")


_CLASSES = (BBAKE_UL_bake_sets, BBAKE_UL_bake_queue, BBAKE_UL_aovs)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
