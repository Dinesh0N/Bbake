"""Redesigned Blender 5.3 N-Panel UI for Bbake (clean collapsible cards + live progress)."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from .. import NATIVE_MODULE, NATIVE_ERROR


class BBAKE_PT_main(Panel):
    bl_label = "Bbake"
    bl_idname = "BBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Bbake"

    def draw(self, context):
        layout = self.layout
        props = context.scene.bbake

        # Header / Engine Status Badge
        hdr = layout.box()
        row = hdr.row(align=True)
        if NATIVE_MODULE is not None:
            simd_tag = NATIVE_MODULE.active_simd_target()
            row.label(text=f"Embree 4 / {simd_tag}", icon="SHADERFX")
            row.operator("bbake.show_capabilities", text="", icon="INFO")
        else:
            row.label(text="Native C++26 module missing", icon="ERROR")
            hdr.label(text=NATIVE_ERROR[:64])

        # --- BAKE SETS & AUTO-MATCH ---
        box = layout.box()
        row = box.row(align=True)
        icon = "TRIA_DOWN" if props.show_sets else "TRIA_RIGHT"
        row.prop(props, "show_sets", text="Bake Sets & Auto-Match", icon=icon, emboss=False)
        if props.show_sets:
            row = box.row(align=True)
            row.operator("bbake.auto_match_name", icon="VIEWZOOM")
            row.operator("bbake.auto_match_spatial", icon="SNAP_ON")
            row.operator("bbake.add_set_from_selection", text="", icon="ADD")
            row.operator("bbake.remove_set", text="", icon="REMOVE")

            box.template_list(
                "BBAKE_UL_bake_sets", "", props, "bake_sets", props, "bake_sets_index", rows=3
            )
            r = box.row(align=True)
            r.prop(props, "cage_offset", slider=True)
            r.operator(
                "bbake.toggle_cage_preview",
                text="Preview",
                icon="HIDE_OFF" if props.cage_preview_active else "HIDE_ON",
                depress=props.cage_preview_active,
            )
            r2 = box.row(align=True)
            r2.prop(props, "max_ray_distance")
            r2.prop(props, "cage_mode", text="")

        # --- MAPS & PRESETS ---
        box = layout.box()
        row = box.row(align=True)
        icon = "TRIA_DOWN" if props.show_maps else "TRIA_RIGHT"
        row.prop(props, "show_maps", text="Maps & Presets", icon=icon, emboss=False)
        if props.show_maps:
            pr = box.row(align=True)
            pr.prop(props, "map_preset", text="")
            pr.operator("bbake.preset_save", text="", icon="FILE_TICK")
            pr.operator("bbake.preset_load", text="", icon="FILE_FOLDER")
            pr.operator("bbake.preset_reset", text="", icon="LOOP_BACK")

            grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.prop(props, "bake_normal_ts")
            grid.prop(props, "bake_ao")
            grid.prop(props, "bake_curvature")
            grid.prop(props, "bake_height")
            grid.prop(props, "bake_thickness")
            grid.prop(props, "bake_bent_normal")
            grid.prop(props, "bake_material_id")
            grid.prop(props, "bake_vertex_col")
            grid.prop(props, "bake_normal_ws")
            grid.prop(props, "bake_uv_transfer")

            box.prop(props, "normal_format")
            box.prop(props, "channel_pack_preset")

        # --- QUALITY & PERFORMANCE ---
        box = layout.box()
        row = box.row(align=True)
        icon = "TRIA_DOWN" if props.show_quality else "TRIA_RIGHT"
        row.prop(props, "show_quality", text="Quality & Performance", icon=icon, emboss=False)
        if props.show_quality:
            rr = box.row(align=True)
            rr.prop(props, "resolution_x", text="")
            rr.label(text="×")
            rr.prop(props, "resolution_y", text="")
            rr.prop(props, "tile_size", text="")

            sr = box.row(align=True)
            sr.prop(props, "samples")
            sr.prop(props, "use_adaptive", toggle=True)
            box.prop(props, "sampling_pattern")
            box.prop(props, "padding_px")
            box.prop(props, "backend")

        # --- OUTPUT & BATCH QUEUE ---
        box = layout.box()
        row = box.row(align=True)
        icon = "TRIA_DOWN" if props.show_output else "TRIA_RIGHT"
        row.prop(props, "show_output", text="Output & Batch Queue", icon=icon, emboss=False)
        if props.show_output:
            box.prop(props, "output_dir", text="")
            fr = box.row(align=True)
            fr.prop(props, "output_format", text="")
            fr.prop(props, "async_save", toggle=True)
            fr.prop(props, "load_into_blender", toggle=True)

            qr = box.row(align=True)
            qr.operator("bbake.queue_add", icon="ADD")
            qr.operator("bbake.queue_clear", text="", icon="TRASH")
            qr.operator("bbake.apply_to_material", text="Apply", icon="MATERIAL")
            box.template_list(
                "BBAKE_UL_bake_queue", "", props, "bake_queue", props, "bake_queue_index", rows=2
            )

        # --- ACTION & LIVE PROGRESS ---
        act = layout.box()
        row = act.row(align=True)
        row.scale_y = 1.6
        if not props.is_baking:
            row.operator(
                "bbake.bake_all",
                text=f"BAKE ALL ({sum(1 for s in props.bake_sets if s.enabled)} SETS)",
                icon="RENDER_STILL",
            )
        else:
            row.enabled = True
            row.operator("bbake.cancel_bake", text="Cancel Bake", icon="CANCEL")

        prog_row = act.row(align=True)
        prog_row.prop(props, "progress_frac", text=props.progress_stage, slider=True)
        if props.progress_detail:
            act.label(text=props.progress_detail)


_CLASSES = (BBAKE_PT_main,)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
