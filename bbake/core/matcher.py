"""High/Low poly auto-matching (_high/_low suffix + spatial bounding-box proximity)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class MatchedBakeSet:
    name: str
    low_names: List[str] = field(default_factory=list)
    high_names: List[str] = field(default_factory=list)


_HIGH_RE = re.compile(r"([._-]?high)(?:[._-]\d+)?$", re.IGNORECASE)
_LOW_RE = re.compile(r"([._-]?low)(?:[._-]\d+)?$", re.IGNORECASE)


def match_by_name(objects, high_suffix: str = "_high", low_suffix: str = "_low") -> List[MatchedBakeSet]:
    """Match scene mesh objects into Bake Sets using configurable _high/_low suffixes."""
    highs: Dict[str, List[str]] = {}
    lows: Dict[str, List[str]] = {}

    hs_low = high_suffix.lower()
    ls_low = low_suffix.lower()

    for obj in objects:
        if getattr(obj, "type", None) != "MESH":
            continue
        lname = obj.name.lower()
        if lname.endswith(hs_low):
            base = obj.name[: -len(high_suffix)]
            highs.setdefault(base.lower(), []).append(obj.name)
        elif lname.endswith(ls_low):
            base = obj.name[: -len(low_suffix)]
            lows.setdefault(base.lower(), []).append(obj.name)
        elif _HIGH_RE.search(obj.name):
            base = _HIGH_RE.sub("", obj.name)
            highs.setdefault(base.lower(), []).append(obj.name)
        elif _LOW_RE.search(obj.name):
            base = _LOW_RE.sub("", obj.name)
            lows.setdefault(base.lower(), []).append(obj.name)

    sets: List[MatchedBakeSet] = []
    for base_key in sorted(set(highs.keys()) & set(lows.keys())):
        pretty = base_key.strip("._- ") or "BakeSet"
        sets.append(MatchedBakeSet(name=pretty, low_names=sorted(lows[base_key]), high_names=sorted(highs[base_key])))
    return sets


def _bbox_center(obj) -> Tuple[float, float, float]:
    from mathutils import Vector

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    c = sum(corners, Vector((0.0, 0.0, 0.0))) / 8.0
    return (c.x, c.y, c.z)


def match_by_proximity(high_objs, low_objs) -> List[MatchedBakeSet]:
    """Fallback spatial matcher pairing each high-poly object with its nearest low-poly target."""
    low_centers = [(lo.name, _bbox_center(lo)) for lo in low_objs if getattr(lo, "type", None) == "MESH"]
    groups: Dict[str, List[str]] = {}
    for hi in high_objs:
        if getattr(hi, "type", None) != "MESH" or not low_centers:
            continue
        hc = _bbox_center(hi)
        best_low = min(
            low_centers,
            key=lambda item: (
                (item[1][0] - hc[0]) ** 2 + (item[1][1] - hc[1]) ** 2 + (item[1][2] - hc[2]) ** 2
            ),
        )[0]
        groups.setdefault(best_low, []).append(hi.name)

    return [MatchedBakeSet(name=lo, low_names=[lo], high_names=sorted(his)) for lo, his in sorted(groups.items())]
