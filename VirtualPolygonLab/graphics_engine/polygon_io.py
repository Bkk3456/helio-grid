"""Polygon input/output: parse user text, validate, build shapes from specs.

Everything here is resolution independent. Scene polygons are stored in
NORMALIZED canvas coordinates: (0, 0) = top-left, (1, 1) = bottom-right.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class PolygonError(ValueError):
    """Raised when vertices cannot form a drawable polygon."""


# ------------------------------------------------------------------ parsing
def parse_vertices_text(text: str) -> list[tuple[float, float]]:
    """Accepts any of: "10,20; 30,40; 50,10"  "(10 20) (30 40) (50 10)"  one pair per line."""
    nums = [float(n) for n in _NUMBER.findall(text or "")]
    if not nums:
        raise PolygonError("no numbers found - enter points like 10,20; 30,40; 50,10")
    if len(nums) % 2:
        raise PolygonError(f"odd number of values ({len(nums)}) - every point needs x and y")
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]


# ------------------------------------------------------------------ geometry checks
def signed_area(vertices: np.ndarray) -> float:
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def clean_vertices(vertices: Iterable[Sequence[float]], eps: float = 1e-9) -> np.ndarray:
    """Drop consecutive duplicates (including last == first) and collinear middle points."""
    v = np.asarray(list(vertices), dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(v)):
        raise PolygonError("vertices must be finite numbers")
    out: list[np.ndarray] = []
    for p in v:
        if not out or np.linalg.norm(p - out[-1]) > eps:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= eps:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) <= eps * max(1.0, np.linalg.norm(c - a)):
                dot = np.dot(b - a, c - b)
                if dot >= 0:  # straight-through point, safe to drop
                    out.pop(i)
                    changed = True
                    break
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 * d2 < 0 and d3 * d4 < 0


def is_self_intersecting(vertices: np.ndarray) -> bool:
    n = len(vertices)
    for i in range(n):
        a1, a2 = vertices[i], vertices[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # adjacent through the closing edge
            if _segments_intersect(a1, a2, vertices[j], vertices[(j + 1) % n]):
                return True
    return False


def is_convex(vertices: np.ndarray) -> bool:
    d1 = np.roll(vertices, -1, axis=0) - vertices
    d2 = np.roll(vertices, -2, axis=0) - np.roll(vertices, -1, axis=0)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    cross = cross[np.abs(cross) > 1e-12]
    return bool(cross.size) and bool(np.all(cross > 0) or np.all(cross < 0))


def _all_collinear(v: np.ndarray) -> bool:
    """True if every point lies on one line (a self-intersecting shape can have
    zero signed area and still be fillable, so signed area is not used here)."""
    d = v[1:] - v[0]
    scale = max(float(np.abs(d).max()), 1e-300)
    cross = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    return float(np.abs(cross).max()) <= 1e-12 * scale * scale


def validate_vertices(vertices: Iterable[Sequence[float]]) -> tuple[np.ndarray, list[str]]:
    """Clean + check. Returns (vertices, warnings). Raises PolygonError if unusable."""
    v = clean_vertices(vertices)
    if len(v) < 3:
        raise PolygonError(f"need at least 3 distinct points (got {len(v)})")
    if _all_collinear(v):
        raise PolygonError("points are collinear - the polygon has zero area")
    warnings = []
    if is_self_intersecting(v):
        warnings.append("self-intersecting: filled with the even-odd rule (overlaps become holes)")
    elif not is_convex(v):
        warnings.append("concave polygon")
    return v, warnings


def classify(vertices: np.ndarray) -> str:
    if is_self_intersecting(vertices):
        return "self-intersecting"
    return "convex" if is_convex(vertices) else "concave"


def point_in_polygon(px: float, py: float, vertices: np.ndarray) -> bool:
    """Even-odd test, same rule the rasterizer uses."""
    inside = False
    n = len(vertices)
    for i in range(n):
        xa, ya = vertices[i]
        xb, yb = vertices[(i + 1) % n]
        if (ya <= py < yb) or (yb <= py < ya):
            xc = xa + (py - ya) * (xb - xa) / (yb - ya)
            if px >= xc:
                inside = not inside
    return inside


# ------------------------------------------------------------------ preset specs
def _radii(radius: float, width: int, height: int) -> tuple[float, float]:
    """Radius given as a fraction of the shorter side -> normalized (rx, ry) that look round."""
    short = min(width, height)
    return radius * short / width, radius * short / height


def polygon_from_spec(spec: dict, width: int, height: int) -> np.ndarray:
    """Build NORMALIZED vertices from a preset/spec dictionary.

    Supported types: regular, star, star_polygon, rectangle, vertices, pixels.
    """
    kind = spec.get("type", "vertices")
    cx, cy = spec.get("center", [0.5, 0.5])
    rot = math.radians(spec.get("rotation", 0.0)) - math.pi / 2  # first vertex points up

    if kind == "regular":
        n = int(spec["sides"])
        if n < 3:
            raise PolygonError("a regular polygon needs at least 3 sides")
        rx, ry = _radii(spec.get("radius", 0.4), width, height)
        pts = [(cx + rx * math.cos(rot + 2 * math.pi * i / n),
                cy + ry * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]
    elif kind == "star":
        k = int(spec.get("points", 5))
        ro = _radii(spec.get("outer", 0.45), width, height)
        ri = _radii(spec.get("inner", 0.2), width, height)
        pts = []
        for i in range(2 * k):
            rx, ry = ro if i % 2 == 0 else ri
            a = rot + math.pi * i / k
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    elif kind == "star_polygon":  # {n/step}: self-intersecting single loop
        n, step = int(spec.get("points", 5)), int(spec.get("step", 2))
        rx, ry = _radii(spec.get("radius", 0.45), width, height)
        pts = [(cx + rx * math.cos(rot + 2 * math.pi * (i * step % n) / n),
                cy + ry * math.sin(rot + 2 * math.pi * (i * step % n) / n)) for i in range(n)]
    elif kind == "rectangle":
        x, y, w, h = spec["x"], spec["y"], spec["w"], spec["h"]
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    elif kind == "vertices":
        pts = [tuple(p) for p in spec["vertices"]]
    elif kind == "pixels":  # pixel coords relative to a reference resolution
        rw, rh = spec.get("reference", [width, height])
        pts = [(p[0] / rw, p[1] / rh) for p in spec["vertices"]]
    else:
        raise PolygonError(f"unknown preset type {kind!r}")
    v, _ = validate_vertices(pts)
    return v
