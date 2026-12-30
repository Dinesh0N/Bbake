"""Bbake — Ultra-high-performance C++26 Blender 5.3 Baking Extension."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_LIB_DIR = Path(__file__).resolve().parent / "lib"
_DLL_DIR_HANDLE = None
if _LIB_DIR.is_dir():
    if str(_LIB_DIR) not in sys.path:
        sys.path.insert(0, str(_LIB_DIR))
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLE = os.add_dll_directory(str(_LIB_DIR))

NATIVE_MODULE = None
NATIVE_ERROR = ""

try:
    NATIVE_MODULE = importlib.import_module("_bbake_native")
except Exception as exc:  # pragma: no cover
    NATIVE_ERROR = str(exc)


def _register_blender() -> None:
    from .core import properties
    from .operators import bake_ops, cage_ops, match_ops, preset_ops, utility_ops
    from .ui import lists, panels

    properties.register()
    lists.register()
    match_ops.register()
    cage_ops.register()
    bake_ops.register()
    preset_ops.register()
    utility_ops.register()
    panels.register()


def _unregister_blender() -> None:
    from .core import properties
    from .operators import bake_ops, cage_ops, match_ops, preset_ops, utility_ops
    from .ui import lists, panels

    panels.unregister()
    utility_ops.unregister()
    preset_ops.unregister()
    bake_ops.unregister()
    cage_ops.unregister()
    match_ops.unregister()
    lists.unregister()
    properties.unregister()


def register() -> None:
    _register_blender()


def unregister() -> None:
    _unregister_blender()


__all__ = ["NATIVE_MODULE", "NATIVE_ERROR", "register", "unregister"]
