"""Blender 5.3 PropertyGroups for Bbake Bake Sets, EEVEE/Cycles PBR maps, AOVs, Channel Packing, and Live Progress."""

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
    cage_offset_override: FloatProperty(
        name="Cage Offset", default=-1.0, min=-1.0, max=10.0,
        description="-1 uses global cage offset",
    )
    max_ray_override: FloatProperty(name="Max Ray Dist", default=-1.0, min=-1.0, max=50.0)
    low_summary: StringProperty(name="Low", default="")
    high_summary: StringProperty(name="High", default="")


class BbakeQueueItem(PropertyGroup):
    set_name: StringProperty(name="Set")
    resolution: StringProperty(name="Res", default="2048")
    map_count: IntProperty(name="Maps", default=0)
    status: StringProperty(name="Status", default="Pending")
    elapsed_ms: FloatProperty(name="Time (ms)", default=0.0)


class BbakeAOVItem(PropertyGroup):
    name: StringProperty(name="AOV Name")
    enabled: BoolProperty(name="Bake", default=False)


_CP_ITEMS = [
    ("None", "None (Default)", ""),
    ("ao", "AO", ""),
    ("cavity", "Cavity", ""),
    ("curvature", "Curvature", ""),
    ("edge_mask", "Edge Mask", ""),
    ("thickness", "Thickness", ""),
    ("height", "Height", ""),
    ("base_color", "Base Color (R)", ""),
    ("metallic", "Metallic", ""),
    ("roughness", "Roughness", ""),
    ("specular", "Specular IOR Level", ""),
    ("transmission", "Transmission Weight", ""),
    ("ior", "IOR", ""),
    ("coat_weight", "Coat Weight", ""),
    ("coat_roughness", "Coat Roughness", ""),
    ("coat_ior", "Coat IOR", ""),
    ("alpha", "Alpha", ""),
    ("emission", "Emission (R)", ""),
    ("emission_strength", "Emission Strength", ""),
    ("sss_weight", "Subsurface Weight", ""),
    ("sss_scale", "Subsurface Scale", ""),
    ("sheen_weight", "Sheen Weight", ""),
    ("sheen_roughness", "Sheen Roughness", ""),
    ("anisotropic", "Anisotropic", ""),
    ("thin_film_thickness", "Thin Film Thickness", ""),
    ("bump", "Bump", ""),
    ("displacement", "Displacement", ""),
]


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
    show_geo_maps: BoolProperty(default=True)
    show_pbr_maps: BoolProperty(default=True)
    show_cycles_passes: BoolProperty(default=False)
    show_channel_pack: BoolProperty(default=False)
    show_quality: BoolProperty(default=True)
    show_output: BoolProperty(default=True)

    # Render Engine Mode (Full EEVEE & Cycles support)
    render_engine_mode: EnumProperty(
        name="Engine Mode",
        items=[
            ("AUTO", "Auto (Follow Scene)", "Respect active scene engine (EEVEE or Cycles) + Embree 4 C++26"),
            ("EEVEE", "EEVEE + C++26", "Full BLENDER_EEVEE compatibility & EEVEE-ready material wiring"),
            ("CYCLES", "Cycles + C++26", "Full Cycles PBR sockets, lighting passes, AOVs & lightmaps"),
            ("NATIVE_ONLY", "C++26 Only (Fastest)", "Skip Blender shader baking; bake Embree 4 geometric maps only"),
        ],
        default="AUTO",
    )
    cycles_device: EnumProperty(
        name="Cycles Device",
        items=[("CPU", "CPU", ""), ("GPU", "GPU", "")],
        default="CPU",
    )
    cycles_bake_samples: IntProperty(
        name="Pass Samples", default=16, min=1, max=4096,
        description="Samples for Cycles lighting/lightmap passes (PBR sockets always bake at 1 sample)",
    )

    # Bake Sets & matching
    bake_sets: CollectionProperty(type=BbakeSetItem)
    bake_sets_index: IntProperty(default=0)
    high_suffix: StringProperty(name="High Suffix", default="_high")
    low_suffix: StringProperty(name="Low Suffix", default="_low")

    # AOVs & Active Node Bake
    aov_items: CollectionProperty(type=BbakeAOVItem)
    aov_index: IntProperty(default=0)
    bake_active_node: BoolProperty(name="Bake Active Node Output", default=False)
    active_node_socket_index: IntProperty(name="Socket Index", default=0, min=0, max=64)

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

    # Presets
    map_preset: EnumProperty(
        name="Preset",
        items=[
            ("PBR_STANDARD", "PBR Standard", "Normal (GL), AO, Curvature, Height + Core PBR"),
            ("FULL_OPENPBR", "Full OpenPBR (All Maps)", "Includes Transmission, Coat, Alpha, Roughness, Emission, Metallic, SSS, Specular"),
            ("UNREAL_ORM", "Unreal Engine (DX + ORM)", "DirectX Normal, AO, Bent, Core PBR + ORM"),
            ("UNITY_HDRP", "Unity HDRP/URP", "OpenGL Normal, AO, Height, PBR + MaskMap"),
            ("GODOT_ORM", "Godot 4 (GL + ORM)", "OpenGL Normal, AO, Height, PBR + ORM"),
            ("MASKING_IDS", "Masking & IDs", "World Normal, AO, Bent, Curvature, Cavity, Edge, Thick, Pos, ID, VCol"),
            ("LIGHTMAP_CYCLES", "Cycles Lightmap", "Lightmap, Shadow, AO, HDR Emission"),
            ("CUSTOM", "Custom", "User-selected maps"),
        ],
        default="PBR_STANDARD",
        update=_update_preset,
    )

    # --- Geometric Maps (C++26 Embree 4 single-pass) ---
    bake_normal_ts: BoolProperty(name="Normal (TS)", default=True)
    bake_normal_ws: BoolProperty(name="Normal (WS)", default=False)
    bake_ao: BoolProperty(name="AO", default=True)
    bake_bent_normal: BoolProperty(name="Bent Normal", default=False)
    bake_curvature: BoolProperty(name="Curvature", default=True)
    bake_cavity: BoolProperty(name="Cavity", default=False)
    bake_edge_mask: BoolProperty(name="Edge Mask", default=False)
    bake_thickness: BoolProperty(name="Thickness", default=False)
    bake_height: BoolProperty(name="Height / Disp", default=True)
    bake_position: BoolProperty(name="Position", default=False)
    bake_material_id: BoolProperty(name="Material ID", default=True)
    bake_vertex_col: BoolProperty(name="Vertex Color", default=False)
    bake_uv_transfer: BoolProperty(name="UV Transfer", default=False)

    # --- PBR Principled BSDF Maps (EEVEE & Cycles) ---
    bake_base_color: BoolProperty(name="Base Color", default=True)
    bake_metallic: BoolProperty(name="Metallic", default=True)
    bake_roughness: BoolProperty(name="Roughness", default=True)
    bake_specular: BoolProperty(name="Specular", default=False)
    bake_specular_tint: BoolProperty(name="Spec Tint", default=False)
    bake_transmission: BoolProperty(name="Transmission", default=False)
    bake_ior: BoolProperty(name="IOR", default=False)
    bake_coat_weight: BoolProperty(name="Coat Weight", default=False)
    bake_coat_roughness: BoolProperty(name="Coat Rough", default=False)
    bake_coat_ior: BoolProperty(name="Coat IOR", default=False)
    bake_coat_tint: BoolProperty(name="Coat Tint", default=False)
    bake_coat_normal: BoolProperty(name="Coat Normal", default=False)
    bake_alpha: BoolProperty(name="Alpha", default=True)
    bake_emission: BoolProperty(name="Emission", default=True)
    bake_emission_strength: BoolProperty(name="Emit Str", default=False)
    bake_emission_hdr: BoolProperty(name="Emit (HDR)", default=False)
    bake_sss_weight: BoolProperty(name="Subsurface", default=False)
    bake_sss_scale: BoolProperty(name="SSS Scale", default=False)
    bake_sss_radius: BoolProperty(name="SSS Radius", default=False)
    bake_sheen_weight: BoolProperty(name="Sheen", default=False)
    bake_sheen_roughness: BoolProperty(name="Sheen Rough", default=False)
    bake_sheen_tint: BoolProperty(name="Sheen Tint", default=False)
    bake_anisotropic: BoolProperty(name="Anisotropic", default=False)
    bake_anisotropic_rotation: BoolProperty(name="Aniso Rot", default=False)
    bake_thin_film_thickness: BoolProperty(name="Thin Film", default=False)
    bake_thin_film_ior: BoolProperty(name="ThinFilm IOR", default=False)
    bake_bump: BoolProperty(name="Bump Height", default=False)
    bake_displacement: BoolProperty(name="Displacement", default=False)

    # --- Cycles Lighting Passes ---
    bake_pass_combined: BoolProperty(name="Combined", default=False)
    bake_pass_diffuse: BoolProperty(name="Diffuse Pass", default=False)
    bake_pass_glossy: BoolProperty(name="Glossy Pass", default=False)
    bake_pass_transmission: BoolProperty(name="Trans Pass", default=False)
    bake_pass_shadow: BoolProperty(name="Shadow", default=False)
    bake_pass_environment: BoolProperty(name="Environment", default=False)
    bake_pass_lightmap: BoolProperty(name="Lightmap", default=False)

    # --- Post-Process Modifiers (C++26 SIMD) ---
    normal_format: EnumProperty(
        name="Normal Space",
        items=[("OPENGL", "OpenGL (+Y)", ""), ("DIRECTX", "DirectX (-Y)", "")],
        default="OPENGL",
    )
    roughness_to_gloss: BoolProperty(name="Roughness → Gloss", default=False)
    coat_roughness_to_gloss: BoolProperty(name="Coat Rough → Gloss", default=False)
    multiply_ao_into_diffuse: BoolProperty(name="Diffuse × AO", default=False)
    ao_multiply_strength: FloatProperty(name="AO Strength", default=1.0, min=0.0, max=1.0, subtype="FACTOR")

    # --- Channel Packing (Presets + Custom) ---
    channel_pack_preset: EnumProperty(
        name="Pack Preset",
        items=[
            ("NONE", "None", ""),
            ("ORM", "ORM (R:AO G:Rough B:Metal)", ""),
            ("UNITY_MASK", "Unity Mask (Metal/AO/H/Smooth)", ""),
            ("METALLIC_SMOOTH", "Metallic + Smoothness", ""),
            ("COAT_PACK", "Coat (Weight/Rough/IOR)", ""),
            ("TRANS_SPEC", "Trans / Spec / Alpha", ""),
            ("ACT", "ACT (AO/Curv/Thick/Cavity)", ""),
            ("CUSTOM", "Custom R/G/B/A", ""),
        ],
        default="NONE",
    )
    cp_name: StringProperty(name="Pack Name", default="PackedTex")
    cp_r: EnumProperty(name="R", items=_CP_ITEMS, default="ao")
    cp_g: EnumProperty(name="G", items=_CP_ITEMS, default="roughness")
    cp_b: EnumProperty(name="B", items=_CP_ITEMS, default="metallic")
    cp_a: EnumProperty(name="A", items=_CP_ITEMS, default="None")
    cp_inv_r: BoolProperty(name="Inv R", default=False)
    cp_inv_g: BoolProperty(name="Inv G", default=False)
    cp_inv_b: BoolProperty(name="Inv B", default=False)
    cp_inv_a: BoolProperty(name="Inv A", default=False)
    cp_def_r: FloatProperty(name="Def R", default=1.0, min=0.0, max=1.0)
    cp_def_g: FloatProperty(name="Def G", default=0.5, min=0.0, max=1.0)
    cp_def_b: FloatProperty(name="Def B", default=0.0, min=0.0, max=1.0)
    cp_def_a: FloatProperty(name="Def A", default=1.0, min=0.0, max=1.0)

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
    aa_factor: EnumProperty(
        name="SSAA",
        items=[("1", "1× (Off)", ""), ("2", "2× SSAA", ""), ("4", "4× SSAA", "")],
        default="1",
    )
    tile_size: EnumProperty(
        name="Tile Size",
        items=[("32", "32×32 (Z)", ""), ("64", "64×64 (Z)", ""), ("128", "128×128 (Z)", "")],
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
    denoise_strength: FloatProperty(
        name="Denoise", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Edge-preserving C++26 bilateral denoise (AO, Bent, Thickness, Cavity)",
    )
    padding_px: IntProperty(name="Padding (JFA)", default=16, min=0, max=256)
    auto_udim: BoolProperty(name="Auto-Detect UDIMs", default=True)
    ao_distance: FloatProperty(name="AO Dist", default=0.5, min=0.01, max=50.0, subtype="DISTANCE")
    cavity_distance: FloatProperty(name="Cavity Dist", default=0.05, min=0.001, max=5.0, subtype="DISTANCE")
    thickness_distance: FloatProperty(name="Thick Dist", default=0.5, min=0.01, max=50.0, subtype="DISTANCE")
    curvature_radius: FloatProperty(name="Curv Radius", default=0.02, min=0.0005, max=5.0, subtype="DISTANCE")
    curvature_strength: FloatProperty(name="Curv Strength", default=2.0, min=0.1, max=20.0)
    height_min: FloatProperty(name="Height Min", default=-0.1, min=-10.0, max=10.0)
    height_max: FloatProperty(name="Height Max", default=0.1, min=-10.0, max=10.0)
    backend: EnumProperty(
        name="C++ Backend",
        items=[
            ("AUTO", "Auto (Vulkan → Embree4)", "Use GPU ray_query when available, else Embree 4 CPU"),
            ("CPU_EMBREE", "CPU (Embree 4 + SIMD)", "Force Intel Embree 4 + oneTBB"),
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
            ("PNG16", "PNG 16-bit", "Lossless 16-bit"),
            ("PNG8", "PNG 8-bit", "Fast 8-bit"),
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


_CLASSES = (BbakeSetObjectItem, BbakeSetItem, BbakeQueueItem, BbakeAOVItem, BbakeSceneProps)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bbake = PointerProperty(type=BbakeSceneProps)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "bbake"):
        del bpy.types.Scene.bbake
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
