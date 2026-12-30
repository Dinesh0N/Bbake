"""Utility operators: Dual EEVEE/Cycles Principled BSDF builder, AOV refresh, UV health check, and engine info."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.bridge import analyze_uv_health, require_native
from ..core.shader_baker import SRGB_MAP_KEYS, get_eevee_engine_id


def _wire_image(nt, bsdf, img_name: str, socket_names, colorspace: str, loc, strength_link=None):
    img = bpy.data.images.get(img_name)
    if img is None:
        return None
    try:
        img.colorspace_settings.name = colorspace
    except TypeError:
        pass
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = loc
    for nm in socket_names:
        if nm in bsdf.inputs:
            if strength_link is not None:
                nt.links.new(tex.outputs["Color"], strength_link)
            else:
                nt.links.new(tex.outputs["Color"], bsdf.inputs[nm])
            return tex
    return tex


class BBAKE_OT_apply_to_material(Operator):
    bl_idname = "bbake.apply_to_material"
    bl_label = "Apply Dual EEVEE/Cycles Mat"
    bl_description = "Wire all baked PBR/OpenPBR maps into a Blender 5.3 Principled BSDF compatible with both EEVEE and Cycles"

    def execute(self, context):
        props = context.scene.bbake
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            self.report({"WARNING"}, "Select a target low-poly mesh first.")
            return {"CANCELLED"}
        if not (0 <= props.bake_sets_index < len(props.bake_sets)):
            self.report({"WARNING"}, "Select a Bake Set first.")
            return {"CANCELLED"}

        set_name = props.bake_sets[props.bake_sets_index].name
        mat = bpy.data.materials.new(name=f"{set_name}_Baked")
        nt = mat.node_tree
        nt.nodes.clear()

        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        out_n.location = (650, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (250, 0)
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

        def img_of(key: str):
            return bpy.data.images.get(f"{set_name}_{key}")

        # Base Color (optionally multiplied with AO)
        bc_img = img_of("base_color")
        ao_img = img_of("ao")
        if bc_img is not None and ao_img is not None:
            bc_tex = _wire_image(nt, bsdf, bc_img.name, (), "sRGB", (-520, 420))
            ao_tex = _wire_image(nt, bsdf, ao_img.name, (), "Non-Color", (-520, 180))
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 0.65
            mix.location = (-160, 320)
            nt.links.new(bc_tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(ao_tex.outputs["Color"], mix.inputs["B"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        elif bc_img is not None:
            _wire_image(nt, bsdf, bc_img.name, ("Base Color",), "sRGB", (-420, 400))
        elif ao_img is not None:
            _wire_image(nt, bsdf, ao_img.name, ("Base Color",), "Non-Color", (-420, 400))

        # Core & OpenPBR sockets
        bindings = [
            ("metallic", ("Metallic",), "Non-Color", (-420, 120)),
            ("roughness", ("Roughness",), "Non-Color", (-420, -120)),
            ("specular", ("Specular IOR Level", "Specular"), "Non-Color", (-720, 120)),
            ("specular_tint", ("Specular Tint",), "sRGB", (-720, -120)),
            ("transmission", ("Transmission Weight", "Transmission"), "Non-Color", (-720, -360)),
            ("ior", ("IOR",), "Non-Color", (-720, -600)),
            ("coat_weight", ("Coat Weight", "Clearcoat"), "Non-Color", (-1020, 360)),
            ("coat_roughness", ("Coat Roughness", "Clearcoat Roughness"), "Non-Color", (-1020, 120)),
            ("coat_ior", ("Coat IOR",), "Non-Color", (-1020, -120)),
            ("coat_tint", ("Coat Tint",), "sRGB", (-1020, -360)),
            ("alpha", ("Alpha",), "Non-Color", (-420, -360)),
            ("emission", ("Emission Color", "Emission"), "sRGB", (-420, -600)),
            ("emission_strength", ("Emission Strength",), "Non-Color", (-420, -840)),
            ("sss_weight", ("Subsurface Weight", "Subsurface"), "Non-Color", (-1020, -600)),
            ("sss_scale", ("Subsurface Scale",), "Non-Color", (-1020, -840)),
            ("sheen_weight", ("Sheen Weight", "Sheen"), "Non-Color", (-1320, 120)),
            ("sheen_roughness", ("Sheen Roughness",), "Non-Color", (-1320, -120)),
            ("anisotropic", ("Anisotropic",), "Non-Color", (-1320, -360)),
            ("thin_film_thickness", ("Thin Film Thickness",), "Non-Color", (-1320, -600)),
        ]
        for key, sockets, cs, loc in bindings:
            img = img_of(key)
            if img is not None:
                _wire_image(nt, bsdf, img.name, sockets, cs, loc)

        # Normal Map
        normal_img = img_of("normal_ts")
        if normal_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = normal_img
            tex.location = (-420, -1080)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.location = (-80, -1080)
            nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        # Displacement / Height
        disp_img = img_of("displacement") or img_of("height")
        if disp_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = disp_img
            tex.location = (180, -620)
            disp = nt.nodes.new("ShaderNodeDisplacement")
            disp.inputs["Scale"].default_value = 0.05
            disp.location = (440, -620)
            nt.links.new(tex.outputs["Color"], disp.inputs["Height"])
            nt.links.new(disp.outputs["Displacement"], out_n.inputs["Displacement"])

        # EEVEE 5.3 Material Flags for Alpha & Raytraced Transmission
        if img_of("alpha") is not None and hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if img_of("transmission") is not None:
            if hasattr(mat, "use_raytrace_refraction"):
                mat.use_raytrace_refraction = True
            eevee = getattr(context.scene, "eevee", None)
            if eevee is not None and hasattr(eevee, "use_raytracing"):
                eevee.use_raytracing = True

        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
        self.report({"INFO"}, f"Applied dual EEVEE/Cycles material '{mat.name}' to '{obj.name}'.")
        return {"FINISHED"}


class BBAKE_OT_refresh_aovs(Operator):
    bl_idname = "bbake.refresh_aovs"
    bl_label = "Refresh AOVs"
    bl_description = "Sync Shader AOVs from the active View Layer"

    def execute(self, context):
        props = context.scene.bbake
        props.aov_items.clear()
        for aov in context.view_layer.aovs:
            item = props.aov_items.add()
            item.name = aov.name
            item.enabled = True
        self.report({"INFO"}, f"Found {len(props.aov_items)} Shader AOV(s).")
        return {"FINISHED"}


class BBAKE_OT_uv_health_check(Operator):
    bl_idname = "bbake.uv_health_check"
    bl_label = "UV Health Check"
    bl_description = "Inspect target low-poly meshes for missing UVs, degenerate triangles, and UDIM tiles"

    def execute(self, context):
        props = context.scene.bbake
        targets = []
        for bs in props.bake_sets:
            if bs.enabled and bs.low_objects and bs.low_objects[0].obj is not None:
                targets.append(bs.low_objects[0].obj)
        if not targets and context.active_object and context.active_object.type == "MESH":
            targets.append(context.active_object)
        if not targets:
            self.report({"WARNING"}, "No low-poly target meshes found.")
            return {"CANCELLED"}
        reports = [analyze_uv_health(o) for o in targets]
        self.report({"INFO"}, " | ".join(reports))
        return {"FINISHED"}


class BBAKE_OT_pbr_select_core(Operator):
    bl_idname = "bbake.pbr_select_all"
    bl_label = "All Core PBR"

    def execute(self, context):
        p = context.scene.bbake
        for k in (
            "bake_base_color", "bake_metallic", "bake_roughness", "bake_specular",
            "bake_transmission", "bake_coat_weight", "bake_coat_roughness",
            "bake_alpha", "bake_emission", "bake_emission_strength",
            "bake_sss_weight", "bake_sheen_weight",
        ):
            setattr(p, k, True)
        p.map_preset = "CUSTOM"
        return {"FINISHED"}


class BBAKE_OT_pbr_select_none(Operator):
    bl_idname = "bbake.pbr_select_none"
    bl_label = "Clear PBR"

    def execute(self, context):
        p = context.scene.bbake
        for k in (
            "bake_base_color", "bake_metallic", "bake_roughness", "bake_specular", "bake_specular_tint",
            "bake_transmission", "bake_ior", "bake_coat_weight", "bake_coat_roughness", "bake_coat_ior",
            "bake_coat_tint", "bake_coat_normal", "bake_alpha", "bake_emission", "bake_emission_strength",
            "bake_emission_hdr", "bake_sss_weight", "bake_sss_scale", "bake_sss_radius",
            "bake_sheen_weight", "bake_sheen_roughness", "bake_sheen_tint",
            "bake_anisotropic", "bake_anisotropic_rotation",
            "bake_thin_film_thickness", "bake_thin_film_ior", "bake_bump", "bake_displacement",
        ):
            setattr(p, k, False)
        p.map_preset = "CUSTOM"
        return {"FINISHED"}


class BBAKE_OT_show_capabilities(Operator):
    bl_idname = "bbake.show_capabilities"
    bl_label = "Engine Info"
    bl_description = "Display active C++26 engine backends and Blender EEVEE/Cycles status"

    def execute(self, context):
        native = require_native()
        info = native.capabilities_summary()
        eng = context.scene.render.engine
        self.report({"INFO"}, f"{info} | Scene:{eng} (EEVEE id={get_eevee_engine_id()})")
        return {"FINISHED"}


_CLASSES = (
    BBAKE_OT_apply_to_material,
    BBAKE_OT_refresh_aovs,
    BBAKE_OT_uv_health_check,
    BBAKE_OT_pbr_select_core,
    BBAKE_OT_pbr_select_none,
    BBAKE_OT_show_capabilities,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
