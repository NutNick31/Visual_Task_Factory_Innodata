"""Re-derive chart data from the rendered SVG, independently of the generator's data.

Bars are measured from their drawn rectangles, line values from their drawn vertices, and pie
percentages from the angular extent of each drawn wedge. Values are mapped back to data units
using the drawn axes frame and the axis maximum.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _points(d: str) -> list[tuple[float, float]]:
    nums = [float(x) for x in _NUM.findall(d)]
    return list(zip(nums[0::2], nums[1::2]))


def _first_path_d(g) -> str | None:
    for el in g.iter():
        if el.tag.endswith("path") and el.get("d"):
            return el.get("d")
    return None


def _bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def parse(svg_path: Path) -> dict:
    root = ET.parse(svg_path).getroot()
    groups = {g.get("id"): g for g in root.iter() if g.tag.endswith("g") and g.get("id")}
    out: dict = {"axes": None, "bars": {}, "lines": {}, "wedges": {}}
    if "patch_2" in groups:
        d = _first_path_d(groups["patch_2"])
        if d:
            out["axes"] = _bbox(_points(d))
    for gid, g in groups.items():
        d = _first_path_d(g)
        if not d:
            continue
        if gid.startswith("bar::"):
            out["bars"][gid[5:]] = _bbox(_points(d))
        elif gid.startswith("line::"):
            out["lines"][gid[6:]] = _points(d)
        elif gid.startswith("wedge::"):
            out["wedges"][gid[7:]] = _points(d)
    if out["wedges"]:
        out["wedge_pct"] = _wedge_percentages(out["wedges"])
    return out


def _wedge_percentages(wedges: dict[str, list]) -> dict[str, float]:
    # The pie centre is the one vertex shared by every wedge.
    counts = Counter((round(x, 1), round(y, 1)) for pts in wedges.values() for x, y in set(pts))
    (cx, cy), _ = counts.most_common(1)[0]
    pct = {}
    for label, pts in wedges.items():
        arc = [p for p in pts if math.hypot(p[0] - cx, p[1] - cy) > 1.0]
        total = 0.0
        for (x1, y1), (x2, y2) in zip(arc, arc[1:]):
            a1, a2 = math.atan2(y1 - cy, x1 - cx), math.atan2(y2 - cy, x2 - cx)
            da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
            total += da
        pct[label] = abs(math.degrees(total)) / 3.6
    return pct


def chart_values(task_data: dict, subtype: str, svg_path: Path) -> dict:
    """Return a data dict shaped like the generator's, but with values measured from the SVG."""
    s = parse(svg_path)
    if subtype == "bar":
        x0, y0, x1, y1 = s["axes"]
        vals = {}
        for label, (bx0, by0, bx1, by1) in s["bars"].items():
            if task_data["orientation"] == "vertical":
                vals[label] = (by1 - by0) / (y1 - y0) * task_data["axis_max"]
            else:
                vals[label] = (bx1 - bx0) / (x1 - x0) * task_data["axis_max"]
        return {**task_data, "values": vals, "labels": list(vals)}
    if subtype == "line":
        x0, y0, x1, y1 = s["axes"]
        series = {}
        for name, pts in s["lines"].items():
            pts = sorted(pts)  # by x: month order
            series[name] = [(y1 - y) / (y1 - y0) * task_data["axis_max"] for _, y in pts]
        return {**task_data, "series": series}
    if subtype == "pie":
        vals = s["wedge_pct"]
        return {**task_data, "values": vals, "labels": list(vals)}
    raise ValueError(subtype)
