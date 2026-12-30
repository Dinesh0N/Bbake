"""Redesigned Blender 5.3 N-Panel UI for Bbake (Full EEVEE & Cycles + OpenPBR + C++26)."""

from __future__ import annotations

import bpy
from bpy.types import Panel

from .. import NATIVE_ERROR, NATIVE_MODULE


class BBAKE_PT_main(Panel):
    bl_label = "Bbake"
    bl_idname = "BBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Bbake"

    def draw(self, context):
        layout = self.layout
        props = context.scene.bbake

        # --- HEADER / ENGINE STATUS & MODE ---
        hdr = layout.box()
        row = hdr.row(align=True)
        if NATIVE_MODULE is not None:
            simd_tag = NATIVE_MODULE.active_simd_target()
            eng = context.scene.render.engine.replace("BLENDER_", "")
            row.label(text=f"Embree 4 / {simd_tag} | {eng}", icon="SHADERFX")
            row.operator("bbake.show_capabilities", text="", icon="INFO")
        else:
            row.label(text="Native C++26 module missing", icon="ERROR")
            hdr.label(text=NATIVE_ERROR[:64])

        er = hdr.row(align=True)
        er.prop(props, "render_engine_mode", text="")
        if props.render_engine_mode != "NATIVE_ONLY":
            er.prop(props, "cycles_device", text="")

        # --- BAKE SETS & AUTO-MATCH ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(
            props, "show_sets", text="Bake Sets & Auto-Match",
            icon="TRIA_DOWN" if props.show_sets else "TRIA_RIGHT", emboss=False,
        )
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
                "bbake.toggle_cage_preview", text="Preview",
                icon="HIDE_OFF" if props.cage_preview_active else "HIDE_ON",
                depress=props.cage_preview_active,
            )
            r2 = box.row(align=True)
            r2.prop(props, "max_ray_distance")
            r2.prop(props, "cage_mode", text="")

        # --- PRESET BAR ---
        pbox = layout.box()
        pr = pbox.row(align=True)
        pr.prop(props, "map_preset", text="Preset")
        pr.operator("bbake.preset_save", text="", icon="FILE_TICK")
        pr.operator("bbake.preset_load", text="", icon="FILE_FOLDER")
        pr.operator("bbake.preset_reset", text="", icon="LOOP_BACK")

        # --- GEOMETRIC MAPS (C++26 EMBREE 4) ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(
            props, "show_geo_maps", text="Geometric Maps (C++26)",
            icon="TRIA_DOWN" if props.show_geo_maps else "TRIA_RIGHT", emboss=False,
        )
        if props.show_geo_maps:
            grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.prop(props, "bake_normal_ts")
            grid.prop(props, "bake_ao")
            grid.prop(props, "bake_curvature")
            grid.prop(props, "bake_cavity")
            grid.prop(props, "bake_edge_mask")
            grid.prop(props, "bake_height")
            grid.prop(props, "bake_thickness")
            grid.prop(props, "bake_bent_normal")
            grid.prop(props, "bake_position")
            grid.prop(props, "bake_material_id")
            grid.prop(props, "bake_vertex_col")
            grid.prop(props, "bake_normal_ws")
            grid.prop(props, "bake_uv_transfer")

        # --- PBR PRINCIPLED BSDF MAPS (EEVEE & CYCLES) ---
        if props.render_engine_mode != "NATIVE_ONLY":
            box = layout.box()
            row = box.row(align=True)
            row.prop(
                props, "show_pbr_maps", text="PBR Maps (EEVEE & Cycles)",
                icon="TRIA_DOWN" if props.show_pbr_maps else "TRIA_RIGHT", emboss=False,
            )
            if props.show_pbr_maps:
                br = box.row(align=True)
                br.operator("bbake.pbr_select_all", text="All Core", icon="CHECKBOX_HLT")
                br.operator("bbake.pbr_select_none", text="Clear", icon="CHECKBOX_DEHLT")

                col = box.column(align=True)
                col.label(text="Core & Surface:", icon="MATERIAL")
                g1 = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                g1.prop(props, "bake_base_color")
                g1.prop(props, "bake_metallic")
                g1.prop(props, "bake_roughness")
                g1.prop(props, "bake_alpha")

                col.label(text="Specular & Transmission:", icon="SHADING_RENDERED")
                g2 = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                g2.prop(props, "bake_specular")
                g2.prop(props, "bake_specular_tint")
                g2.prop(props, "bake_transmission")
                g2.prop(props, "bake_ior")

                col.label(text="Coat & Emission:", icon="LIGHT")
                g3 = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                g3.prop(props, "bake_coat_weight")
                g3.prop(props, "bake_coat_roughness")
                g3.prop(props, "bake_coat_ior")
                g3.prop(props, "bake_coat_tint")
                g3.prop(props, "bake_coat_normal")
                g3.prop(props, "bake_emission")
                g3.prop(props, "bake_emission_strength")
                g3.prop(props, "bake_emission_hdr")

                col.label(text="Subsurface, Sheen & Extra:", icon="MOD_SMOOTH")
                g4 = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                g4.prop(props, "bake_sss_weight")
                g4.prop(props, "bake_sss_scale")
                g4.prop(props, "bake_sss_radius")
                g4.prop(props, "bake_sheen_weight")
                g4.prop(props, "bake_sheen_roughness")
                g4.prop(props, "bake_sheen_tint")
                g4.prop(props, "bake_anisotropic")
                g4.prop(props, "bake_anisotropic_rotation")
                g4.prop(props, "bake_thin_film_thickness")
                g4.prop(props, "bake_thin_film_ior")
                g4.prop(props, "bake_bump")
                g4.prop(props, "bake_displacement")

            # --- CYCLES PASSES, AOVS & NODE BAKE ---
            box = layout.box()
            row = box.row(align=True)
            row.prop(
                props, "show_cycles_passes", text="Lighting Passes, AOV & Node Bake",
                icon="TRIA_DOWN" if props.show_cycles_passes else "TRIA_RIGHT", emboss=False,
            )
            if props.show_cycles_passes:
                box.prop(props, "cycles_bake_samples")
                gp = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                gp.prop(props, "bake_pass_combined")
                gp.prop(props, "bake_pass_diffuse")
                gp.prop(props, "bake_pass_glossy")
                gp.prop(props, "bake_pass_transmission")
                gp.prop(props, "bake_pass_shadow")
                gp.prop(props, "bake_pass_environment")
                gp.prop(props, "bake_pass_lightmap")

                ar = box.row(align=True)
                ar.label(text="Shader AOVs:")
                ar.operator("bbake.refresh_aovs", text="", icon="FILE_REFRESH")
                if len(props.aov_items) > 0:
                    box.template_list("BBAKE_UL_aovs", "", props, "aov_items", props, "aov_index", rows=2)

                nr = box.row(align=True)
                nr.prop(props, "bake_active_node")
                if props.bake_active_node:
                    nr.prop(props, "active_node_socket_index", text="Out#")

        # --- CHANNEL PACKING & SIMD POST-PROCESS ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(
            props, "show_channel_pack", text="Channel Pack & Post-Process",
            icon="TRIA_DOWN" if props.show_channel_pack else "TRIA_RIGHT", emboss=False,
        )
        if props.show_channel_pack:
            box.prop(props, "normal_format")
            pr1 = box.row(align=True)
            pr1.prop(props, "roughness_to_gloss", toggle=True)
            pr1.prop(props, "coat_roughness_to_gloss", toggle=True)
            pr2 = box.row(align=True)
            pr2.prop(props, "multiply_ao_into_diffuse", toggle=True)
            if props.multiply_ao_into_diffuse:
                pr2.prop(props, "ao_multiply_strength", slider=True)

            box.prop(props, "channel_pack_preset")
            if props.channel_pack_preset == "CUSTOM":
                box.prop(props, "cp_name")
                for ch, inv, df in (
                    ("cp_r", "cp_inv_r", "cp_def_r"),
                    ("cp_g", "cp_inv_g", "cp_def_g"),
                    ("cp_b", "cp_inv_b", "cp_def_b"),
                    ("cp_a", "cp_inv_a", "cp_def_a"),
                ):
                    cr = box.row(align=True)
                    cr.prop(props, ch)
                    cr.prop(props, inv, text="Inv", toggle=True)
                    cr.prop(props, df, text="")

        # --- QUALITY & PERFORMANCE ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(
            props, "show_quality", text="Quality & Performance",
            icon="TRIA_DOWN" if props.show_quality else "TRIA_RIGHT", emboss=False,
        )
        if props.show_quality:
            rr = box.row(align=True)
            rr.prop(props, "resolution_x", text="")
            rr.label(text="×")
            rr.prop(props, "resolution_y", text="")
            rr.prop(props, "aa_factor", text="")

            sr = box.row(align=True)
            sr.prop(props, "samples")
            sr.prop(props, "use_adaptive", toggle=True)
            sr2 = box.row(align=True)
            sr2.prop(props, "sampling_pattern", text="")
            sr2.prop(props, "tile_size", text="")
            dr = box.row(align=True)
            dr.prop(props, "denoise_strength", slider=True)
            dr.prop(props, "padding_px")
            ur = box.row(align=True)
            ur.prop(props, "auto_udim", toggle=True)
            ur.operator("bbake.uv_health_check", text="UV Check", icon="CHECKMARK")
            box.prop(props, "backend")

        # --- OUTPUT & BATCH QUEUE ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(
            props, "show_output", text="Output & Batch Queue",
            icon="TRIA_DOWN" if props.show_output else "TRIA_RIGHT", emboss=False,
        )
        if props.show_output:
            box.prop(props, "output_dir", text="")
            fr = box.row(align=True)
            fr.prop(props, "output_format", text="")
            fr.prop(props, "async_save", toggle=True)
            fr.prop(props, "load_into_blender", toggle=True)

            qr = box.row(align=True)
            qr.operator("bbake.queue_add", icon="ADD")
            qr.operator("bbake.queue_clear", text="", icon="TRASH")
            qr.operator("bbake.apply_to_material", text="Apply Mat", icon="MATERIAL")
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
