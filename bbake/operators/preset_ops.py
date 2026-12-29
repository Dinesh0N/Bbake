"""Preset save/load/reset operators for Bbake."""

from __future__ import annotations

from pathlib import Path
import bpy
from bpy.props import StringProperty
from bpy.types import Operator

from ..core.presets import apply_preset, load_preset_json, save_preset_json


class BBAKE_OT_preset_reset(Operator):
    bl_idname = "bbake.preset_reset"
    bl_label = "Reset Preset"

    def execute(self, context):
        props = context.scene.bbake
        props.map_preset = "PBR_STANDARD"
        apply_preset(props, "PBR_STANDARD")
        return {"FINISHED"}


class BBAKE_OT_preset_save(Operator):
    bl_idname = "bbake.preset_save"
    bl_label = "Save Preset"
    filepath: StringProperty(subtype="FILE_PATH", default="//bbake_preset.json")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        save_preset_json(context.scene.bbake, Path(bpy.path.abspath(self.filepath)))
        self.report({"INFO"}, f"Saved preset to {self.filepath}")
        return {"FINISHED"}


class BBAKE_OT_preset_load(Operator):
    bl_idname = "bbake.preset_load"
    bl_label = "Load Preset"
    filepath: StringProperty(subtype="FILE_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        load_preset_json(context.scene.bbake, Path(bpy.path.abspath(self.filepath)))
        context.scene.bbake.map_preset = "CUSTOM"
        self.report({"INFO"}, f"Loaded preset from {self.filepath}")
        return {"FINISHED"}


_CLASSES = (BBAKE_OT_preset_reset, BBAKE_OT_preset_save, BBAKE_OT_preset_load)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
