"""Utility operators: apply baked textures to Principled BSDF & engine diagnostics."""

from __future__ import annotations

import bpy
from bpy.types import Operator

from ..core.bridge import require_native


class BBAKE_OT_apply_to_material(Operator):
    bl_idname = "bbake.apply_to_material"
    bl_label = "Apply Bakes to Active"
    bl_description = "Wire baked Normal/AO/Height images into a new Blender 5.3 Principled BSDF material"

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
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()

        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        out_n.location = (500, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (200, 0)
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

        normal_img = bpy.data.images.get(f"{set_name}_normal_ts")
        if normal_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = normal_img
            tex.location = (-350, -200)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.location = (-50, -200)
            nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        ao_img = bpy.data.images.get(f"{set_name}_ao")
        if ao_img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = ao_img
            tex.location = (-350, 150)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
        self.report({"INFO"}, f"Applied material '{mat.name}' to '{obj.name}'.")
        return {"FINISHED"}


class BBAKE_OT_show_capabilities(Operator):
    bl_idname = "bbake.show_capabilities"
    bl_label = "Engine Info"
    bl_description = "Display active C++26 engine backends (Embree 4, Highway SIMD, TBB, Vulkan)"

    def execute(self, context):
        native = require_native()
        info = native.capabilities_summary()
        self.report({"INFO"}, info)
        return {"FINISHED"}


_CLASSES = (BBAKE_OT_apply_to_material, BBAKE_OT_show_capabilities)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
