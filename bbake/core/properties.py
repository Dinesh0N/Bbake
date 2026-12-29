"""Blender 5.3 PropertyGroups for Bbake Bake Sets, Queue, Maps, and Engine settings."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import PropertyGroup


class BbakeSetObjectItem(PropertyGroup):
    name: StringProperty(name="Object Name")
    obj: PointerProperty(name="Object", type=bpy.types.Object)


class BbakeSetItem(PropertyGroup):
    name: StringProperty(name="Set Name", default="BakeSet")
    enabled: BoolProperty(name="Enabled", default=True)
    low_objects: CollectionProperty(type=BbakeSetObjectItem)
    high_objects: CollectionProperty(type=BbakeSetObjectItem)
    cage_offset_override: FloatProperty(name="Cage Offset", default=-1.0, min=-1.0, max=10.0,
                                        description="-1 uses global cage offset")
    max_ray_override: FloatProperty(name="Max Ray Dist", default=-1.0, min=-1.0, max=50.0)
    low_summary: StringProperty(name="Low", default="")
    high_summary: StringProperty(name="High", default="")


class BbakeQueueItem(PropertyGroup):
    set_name: StringProperty(name="Set")
    resolution: StringProperty(name="Res", default="2048")
    map_count: IntProperty(name="Maps", default=0)
    status: StringProperty(name="Status", default="Pending")
    elapsed_ms: FloatProperty(name="Time (ms)", default=0.0)


def _update_cage_preview(self, context):
    if getattr(self, "cage_preview_active", False):
        from ..operators.cage_ops import refresh_cage_preview
        refresh_cage_preview(context)


def _update_preset(self, context):
    from .presets import apply_preset
    if self.map_preset != "CUSTOM":
        apply_preset(self, self.map_preset)


class BbakeSceneProps(PropertyGroup):
    # Collapsible UI sections
    show_sets: BoolProperty(default=True)
    show_maps: BoolProperty(default=True)
    show_quality: BoolProperty(default=True)
    show_output: BoolProperty(default=True)

    # Bake Sets & matching
    bake_sets: CollectionProperty(type=BbakeSetItem)
    bake_sets_index: IntProperty(default=0)
    high_suffix: StringProperty(name="High Suffix", default="_high")
    low_suffix: StringProperty(name="Low Suffix", default="_low")

    # Queue
    bake_queue: CollectionProperty(type=BbakeQueueItem)
    bake_queue_index: IntProperty(default=0)

    # Cage & Ray
    cage_offset: FloatProperty(
        name="Cage Offset", default=0.05, min=0.0, max=5.0, subtype="DISTANCE",
        update=_update_cage_preview,
    )
    max_ray_distance: FloatProperty(
        name="Max Ray Dist", default=0.25, min=0.001, max=50.0, subtype="DISTANCE"
    )
    cage_mode: EnumProperty(
        name="Cage Mode",
        items=[
            ("SMOOTH", "Smooth Averaged", "Averaged vertex normals (prevents UV seam splits)"),
            ("HARD", "Hard Geometric", "Original vertex normals"),
        ],
        default="SMOOTH",
        update=_update_cage_preview,
    )
    cage_preview_active: BoolProperty(name="Cage Preview", default=False)

    # Presets & Maps
    map_preset: EnumProperty(
        name="Preset",
        items=[
            ("PBR_STANDARD", "PBR Standard", "Normal (GL), AO, Curvature, Height, MatID"),
            ("UNREAL_ORM", "Unreal Engine (DX + ORM)", "DirectX Normal, AO, Bent Normal, Curvature, MatID + ORM"),
            ("UNITY_HDRP", "Unity HDRP/URP", "OpenGL Normal, AO, Thickness, Height, VCol + Mask"),
            ("MASKING_IDS", "Masking / IDs", "World Normal, AO, Bent, Curvature, Thickness, ID, VCol"),
            ("CUSTOM", "Custom", "User-selected maps"),
        ],
        default="PBR_STANDARD",
        update=_update_preset,
    )
    bake_normal_ts: BoolProperty(name="Normal (TS)", default=True)
    bake_normal_ws: BoolProperty(name="Normal (WS)", default=False)
    bake_ao: BoolProperty(name="AO", default=True)
    bake_bent_normal: BoolProperty(name="Bent Normal", default=False)
    bake_curvature: BoolProperty(name="Curvature", default=True)
    bake_thickness: BoolProperty(name="Thickness", default=False)
    bake_height: BoolProperty(name="Height / Disp", default=True)
    bake_material_id: BoolProperty(name="Material ID", default=True)
    bake_vertex_col: BoolProperty(name="Vertex Color", default=False)
    bake_uv_transfer: BoolProperty(name="UV Transfer", default=False)

    normal_format: EnumProperty(
        name="Normal Space",
        items=[("OPENGL", "OpenGL (+Y)", ""), ("DIRECTX", "DirectX (-Y)", "")],
        default="OPENGL",
    )
    channel_pack_preset: EnumProperty(
        name="Channel Pack",
        items=[
            ("NONE", "None", ""),
            ("ORM", "ORM (R:AO G:Curv B:Height)", ""),
            ("UNITY_MASK", "Unity Mask (H/AO/Thick/Curv)", ""),
            ("AO_CURV_THICK", "ACT (AO/Curv/Thick)", ""),
        ],
        default="NONE",
    )

    # Quality & Performance
    resolution_x: EnumProperty(
        name="Width",
        items=[("512", "512", ""), ("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", ""), ("8192", "8192", "")],
        default="2048",
    )
    resolution_y: EnumProperty(
        name="Height",
        items=[("512", "512", ""), ("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", ""), ("8192", "8192", "")],
        default="2048",
    )
    tile_size: EnumProperty(
        name="Tile Size",
        items=[("32", "32x32 (Z)", ""), ("64", "64x64 (Z)", ""), ("128", "128x128 (Z)", "")],
        default="64",
    )
    samples: IntProperty(name="Samples", default=16, min=1, max=512)
    use_adaptive: BoolProperty(name="Adaptive SS", default=True)
    max_adaptive_samples: IntProperty(name="Max Adaptive", default=64, min=4, max=1024)
    adaptive_threshold: FloatProperty(name="Threshold", default=0.015, min=0.001, max=0.2)
    sampling_pattern: EnumProperty(
        name="Pattern",
        items=[("HALTON", "Stratified Halton", ""), ("BLUE_NOISE", "R2 Blue-Noise", "")],
        default="BLUE_NOISE",
    )
    padding_px: IntProperty(name="Padding (JFA)", default=16, min=0, max=256)
    ao_distance: FloatProperty(name="AO Dist", default=0.5, min=0.01, max=50.0, subtype="DISTANCE")
    thickness_distance: FloatProperty(name="Thick Dist", default=0.5, min=0.01, max=50.0, subtype="DISTANCE")
    curvature_radius: FloatProperty(name="Curv Radius", default=0.02, min=0.0005, max=5.0, subtype="DISTANCE")
    curvature_strength: FloatProperty(name="Curv Strength", default=2.0, min=0.1, max=20.0)
    height_min: FloatProperty(name="Height Min", default=-0.1, min=-10.0, max=10.0)
    height_max: FloatProperty(name="Height Max", default=0.1, min=-10.0, max=10.0)
    backend: EnumProperty(
        name="Backend",
        items=[
            ("AUTO", "Auto (Vulkan -> Embree4)", "Use GPU ray_query when available, else Embree 4 CPU"),
            ("CPU_EMBREE", "CPU (Embree 4 + AVX2)", "Force Intel Embree 4 + oneTBB"),
            ("GPU_VULKAN", "GPU (Vulkan RayQuery)", "Attempt Vulkan compute/ray query with CPU fallback"),
        ],
        default="AUTO",
    )

    # Output
    output_dir: StringProperty(name="Output Dir", subtype="DIR_PATH", default="//bakes/")
    output_format: EnumProperty(
        name="Format",
        items=[
            ("EXR16F", "EXR 16-bit Half", "Fast linear ZIP EXR"),
            ("EXR32F", "EXR 32-bit Float", "Full precision linear EXR"),
            ("PNG16", "PNG 16-bit", "Lossless 16-bit via libspng"),
            ("PNG8", "PNG 8-bit", "Fast 8-bit via libspng"),
            ("TGA8", "TGA 32-bit", "Uncompressed RGBA TGA"),
        ],
        default="EXR16F",
    )
    async_save: BoolProperty(name="Async Disk Write", default=True)
    load_into_blender: BoolProperty(name="Load into Blender", default=True)

    # Live non-blocking progress (read by UI panel)
    is_baking: BoolProperty(default=False)
    progress_frac: FloatProperty(default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    progress_stage: StringProperty(default="Ready")
    progress_detail: StringProperty(default="")


_CLASSES = (BbakeSetObjectItem, BbakeSetItem, BbakeQueueItem, BbakeSceneProps)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bbake = PointerProperty(type=BbakeSceneProps)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "bbake"):
        del bpy.types.Scene.bbake
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
