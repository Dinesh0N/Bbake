"""Built-in artist Map Presets (PBR, Full OpenPBR, Unreal ORM, Unity, Godot, Masking, Lightmap) + JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ALL_MAP_BOOL_KEYS = (
    # Geometric (C++26 Embree 4)
    "bake_normal_ts", "bake_normal_ws", "bake_ao", "bake_bent_normal",
    "bake_curvature", "bake_cavity", "bake_edge_mask", "bake_thickness",
    "bake_height", "bake_position", "bake_material_id", "bake_vertex_col",
    "bake_uv_transfer",
    # PBR Principled BSDF (EEVEE & Cycles)
    "bake_base_color", "bake_metallic", "bake_roughness",
    "bake_specular", "bake_specular_tint",
    "bake_transmission", "bake_ior",
    "bake_coat_weight", "bake_coat_roughness", "bake_coat_ior", "bake_coat_tint", "bake_coat_normal",
    "bake_alpha",
    "bake_emission", "bake_emission_strength", "bake_emission_hdr",
    "bake_sss_weight", "bake_sss_scale", "bake_sss_radius",
    "bake_sheen_weight", "bake_sheen_roughness", "bake_sheen_tint",
    "bake_anisotropic", "bake_anisotropic_rotation",
    "bake_thin_film_thickness", "bake_thin_film_ior",
    "bake_bump", "bake_displacement",
    # Cycles Lighting Passes
    "bake_pass_combined", "bake_pass_diffuse", "bake_pass_glossy",
    "bake_pass_transmission", "bake_pass_shadow", "bake_pass_environment",
    "bake_pass_lightmap",
)

BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "PBR_STANDARD": {
        "label": "PBR Standard (OpenGL)",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_normal_ts": True,
        "bake_ao": True,
        "bake_curvature": True,
        "bake_height": True,
        "bake_base_color": True,
        "bake_metallic": True,
        "bake_roughness": True,
        "bake_alpha": True,
        "bake_emission": True,
        "channel_pack_preset": "NONE",
    },
    "FULL_OPENPBR": {
        "label": "Full OpenPBR (Coat/Trans/SSS/Alpha)",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_normal_ts": True,
        "bake_ao": True,
        "bake_curvature": True,
        "bake_height": True,
        "bake_thickness": True,
        "bake_base_color": True,
        "bake_metallic": True,
        "bake_roughness": True,
        "bake_specular": True,
        "bake_transmission": True,
        "bake_ior": True,
        "bake_coat_weight": True,
        "bake_coat_roughness": True,
        "bake_alpha": True,
        "bake_emission": True,
        "bake_emission_strength": True,
        "bake_sss_weight": True,
        "bake_sss_scale": True,
        "bake_sheen_weight": True,
        "bake_displacement": True,
        "channel_pack_preset": "NONE",
    },
    "UNREAL_ORM": {
        "label": "Unreal Engine (DirectX + ORM)",
        "normal_format": "DIRECTX",
        "output_format": "PNG16",
        "bake_normal_ts": True,
        "bake_ao": True,
        "bake_bent_normal": True,
        "bake_base_color": True,
        "bake_metallic": True,
        "bake_roughness": True,
        "bake_specular": True,
        "bake_alpha": True,
        "bake_emission": True,
        "bake_material_id": True,
        "channel_pack_preset": "ORM",
    },
    "UNITY_HDRP": {
        "label": "Unity HDRP / URP (Mask)",
        "normal_format": "OPENGL",
        "output_format": "PNG16",
        "bake_normal_ts": True,
        "bake_ao": True,
        "bake_height": True,
        "bake_base_color": True,
        "bake_metallic": True,
        "bake_roughness": True,
        "bake_alpha": True,
        "bake_coat_weight": True,
        "bake_emission": True,
        "channel_pack_preset": "UNITY_MASK",
    },
    "GODOT_ORM": {
        "label": "Godot 4 (OpenGL + ORM)",
        "normal_format": "OPENGL",
        "output_format": "PNG16",
        "bake_normal_ts": True,
        "bake_ao": True,
        "bake_height": True,
        "bake_base_color": True,
        "bake_metallic": True,
        "bake_roughness": True,
        "bake_alpha": True,
        "bake_emission": True,
        "bake_coat_weight": True,
        "bake_sss_weight": True,
        "channel_pack_preset": "ORM",
    },
    "MASKING_IDS": {
        "label": "Texturing Masks & IDs",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_normal_ws": True,
        "bake_ao": True,
        "bake_bent_normal": True,
        "bake_curvature": True,
        "bake_cavity": True,
        "bake_edge_mask": True,
        "bake_thickness": True,
        "bake_position": True,
        "bake_material_id": True,
        "bake_vertex_col": True,
        "channel_pack_preset": "NONE",
    },
    "LIGHTMAP_CYCLES": {
        "label": "Cycles Lightmap & Indirect",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_ao": True,
        "bake_pass_lightmap": True,
        "bake_pass_shadow": True,
        "bake_emission_hdr": True,
        "channel_pack_preset": "NONE",
    },
}

CHANNEL_PACK_PRESETS: Dict[str, Dict[str, Any]] = {
    "ORM": {"name": "ORM", "r": "ao", "g": "roughness", "b": "metallic", "a": "None", "inv_g": False},
    "UNITY_MASK": {"name": "MaskMap", "r": "metallic", "g": "ao", "b": "height", "a": "roughness", "inv_a": True},
    "METALLIC_SMOOTH": {"name": "MetalSmooth", "r": "metallic", "g": "metallic", "b": "metallic", "a": "roughness", "inv_a": True},
    "COAT_PACK": {"name": "CoatMask", "r": "coat_weight", "g": "coat_roughness", "b": "coat_ior", "a": "None"},
    "TRANS_SPEC": {"name": "TransSpec", "r": "transmission", "g": "specular", "b": "alpha", "a": "None"},
    "ACT": {"name": "ACT", "r": "ao", "g": "curvature", "b": "thickness", "a": "cavity"},
}


def apply_preset(props, preset_key: str) -> bool:
    data = BUILTIN_PRESETS.get(preset_key)
    if data is None:
        return False
    for k in ALL_MAP_BOOL_KEYS:
        if hasattr(props, k):
            setattr(props, k, False)
    for k, v in data.items():
        if k != "label" and hasattr(props, k):
            setattr(props, k, v)
    return True


def save_preset_json(props, path: Path) -> None:
    keys = list(ALL_MAP_BOOL_KEYS) + [
        "render_engine_mode", "cycles_device", "cycles_bake_samples",
        "normal_format", "output_format", "resolution_x", "resolution_y",
        "aa_factor", "denoise_strength", "samples", "max_adaptive_samples",
        "use_adaptive", "sampling_pattern", "cage_offset", "max_ray_distance",
        "cage_mode", "padding_px", "auto_udim", "roughness_to_gloss",
        "coat_roughness_to_gloss", "multiply_ao_into_diffuse", "ao_multiply_strength",
        "channel_pack_preset",
        "cp_r", "cp_g", "cp_b", "cp_a", "cp_inv_r", "cp_inv_g", "cp_inv_b", "cp_inv_a",
    ]
    payload = {k: getattr(props, k) for k in keys if hasattr(props, k)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_preset_json(props, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for k, v in data.items():
        if hasattr(props, k):
            setattr(props, k, v)
