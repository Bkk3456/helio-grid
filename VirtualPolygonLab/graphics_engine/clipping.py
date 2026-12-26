"""Sutherland-Hodgman polygon clipping against an axis-aligned rectangle."""
from __future__ import annotations

import numpy as np

from .polygon import Polygon


def _clip_edge(points: list[tuple[float, float]], inside, intersect) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    if not points:
        return out
    prev = points[-1]
    for cur in points:
        if inside(cur):
            if not inside(prev):
                out.append(intersect(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(intersect(prev, cur))
        prev = cur
    return out


def clip_vertices(vertices, xmin: float, ymin: float, xmax: float, ymax: float) -> np.ndarray:
    pts = [(float(x), float(y)) for x, y in vertices]

    def at_x(xc):
        return lambda p, q: (xc, p[1] + (q[1] - p[1]) * (xc - p[0]) / (q[0] - p[0]))

    def at_y(yc):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (yc - p[1]) / (q[1] - p[1]), yc)

    pts = _clip_edge(pts, lambda p: p[0] >= xmin, at_x(xmin))
    pts = _clip_edge(pts, lambda p: p[0] <= xmax, at_x(xmax))
    pts = _clip_edge(pts, lambda p: p[1] >= ymin, at_y(ymin))
    pts = _clip_edge(pts, lambda p: p[1] <= ymax, at_y(ymax))
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def clip_polygon(polygon: Polygon, width: int, height: int) -> Polygon | None:
    """Clip to the viewport [0, width] x [0, height]. Returns None if nothing is left."""
    v = clip_vertices(polygon.vertices, 0, 0, width, height)
    if len(v) < 3:
        return None
    clipped = Polygon(v, polygon.color, polygon.name)
    return clipped if clipped.area() > 0 else None
