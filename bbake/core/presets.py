"""Built-in artist Map Presets (PBR, Unreal ORM, Unity, Masking, Sculpt) + JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "PBR_STANDARD": {
        "label": "PBR Standard (OpenGL)",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_normal_ts": True,
        "bake_normal_ws": False,
        "bake_ao": True,
        "bake_bent_normal": False,
        "bake_curvature": True,
        "bake_thickness": False,
        "bake_height": True,
        "bake_material_id": True,
        "bake_vertex_col": False,
        "bake_uv_transfer": False,
        "channel_pack_preset": "NONE",
    },
    "UNREAL_ORM": {
        "label": "Unreal Engine (DirectX + ORM)",
        "normal_format": "DIRECTX",
        "output_format": "PNG16",
        "bake_normal_ts": True,
        "bake_normal_ws": False,
        "bake_ao": True,
        "bake_bent_normal": True,
        "bake_curvature": True,
        "bake_thickness": False,
        "bake_height": False,
        "bake_material_id": True,
        "bake_vertex_col": False,
        "bake_uv_transfer": False,
        "channel_pack_preset": "ORM",
    },
    "UNITY_HDRP": {
        "label": "Unity HDRP / URP (OpenGL + Mask)",
        "normal_format": "OPENGL",
        "output_format": "PNG16",
        "bake_normal_ts": True,
        "bake_normal_ws": False,
        "bake_ao": True,
        "bake_bent_normal": False,
        "bake_curvature": False,
        "bake_thickness": True,
        "bake_height": True,
        "bake_material_id": False,
        "bake_vertex_col": True,
        "bake_uv_transfer": False,
        "channel_pack_preset": "UNITY_MASK",
    },
    "MASKING_IDS": {
        "label": "Texturing Masks (AO / Curv / ID)",
        "normal_format": "OPENGL",
        "output_format": "EXR16F",
        "bake_normal_ts": False,
        "bake_normal_ws": True,
        "bake_ao": True,
        "bake_bent_normal": True,
        "bake_curvature": True,
        "bake_thickness": True,
        "bake_height": False,
        "bake_material_id": True,
        "bake_vertex_col": True,
        "bake_uv_transfer": False,
        "channel_pack_preset": "NONE",
    },
}

CHANNEL_PACK_PRESETS: Dict[str, Dict[str, Any]] = {
    "ORM": {"name": "ORM", "r": "ao", "g": "curvature", "b": "height", "a": "None"},
    "UNITY_MASK": {"name": "MaskMap", "r": "height", "g": "ao", "b": "thickness", "a": "curvature"},
    "AO_CURV_THICK": {"name": "ACT", "r": "ao", "g": "curvature", "b": "thickness", "a": "None"},
}


def apply_preset(props, preset_key: str) -> bool:
    data = BUILTIN_PRESETS.get(preset_key)
    if data is None:
        return False
    for k, v in data.items():
        if k != "label" and hasattr(props, k):
            setattr(props, k, v)
    return True


def save_preset_json(props, path: Path) -> None:
    keys = [
        "normal_format", "output_format", "resolution_x", "resolution_y",
        "samples", "max_adaptive_samples", "use_adaptive", "sampling_pattern",
        "cage_offset", "max_ray_distance", "cage_mode", "padding_px",
        "bake_normal_ts", "bake_normal_ws", "bake_ao", "bake_bent_normal",
        "bake_curvature", "bake_thickness", "bake_height", "bake_material_id",
        "bake_vertex_col", "bake_uv_transfer", "channel_pack_preset",
    ]
    payload = {k: getattr(props, k) for k in keys if hasattr(props, k)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_preset_json(props, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for k, v in data.items():
        if hasattr(props, k):
            setattr(props, k, v)
