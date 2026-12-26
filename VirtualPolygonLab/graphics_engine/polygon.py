"""Polygon module: stores vertices + colour and provides shape factories.

Coordinate system: screen space, origin at the top-left, x to the right,
y downward (same as image rows). A pixel (x, y) covers the square
[x, x+1) x [y, y+1) and is sampled at its centre (x + 0.5, y + 0.5).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from . import transformations as T

Color = tuple[int, int, int]


class Polygon:
    def __init__(self, vertices: Iterable[Sequence[float]], color: Color = (255, 0, 0),
                 name: str = "polygon"):
        v = np.asarray(list(vertices), dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != 2:
            raise ValueError("vertices must be a sequence of (x, y) pairs")
        if len(v) < 3:
            raise ValueError("a polygon needs at least 3 vertices")
        if len(color) != 3 or any(not 0 <= int(c) <= 255 for c in color):
            raise ValueError("color must be an (R, G, B) tuple with values 0-255")
        self.vertices = v
        self.color: Color = tuple(int(c) for c in color)
        self.name = name

    # ---------- geometry ----------
    def signed_area(self) -> float:
        x, y = self.vertices[:, 0], self.vertices[:, 1]
        return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))

    def area(self) -> float:
        return abs(self.signed_area())

    def centroid(self) -> tuple[float, float]:
        a = self.signed_area()
        if abs(a) < 1e-12:  # degenerate: fall back to vertex mean
            m = self.vertices.mean(axis=0)
            return float(m[0]), float(m[1])
        x, y = self.vertices[:, 0], self.vertices[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        cx = float(np.sum((x + xn) * cross) / (6 * a))
        cy = float(np.sum((y + yn) * cross) / (6 * a))
        return cx, cy

    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax)"""
        mn, mx = self.vertices.min(axis=0), self.vertices.max(axis=0)
        return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])

    def is_convex(self) -> bool:
        v = self.vertices
        d1 = np.roll(v, -1, axis=0) - v
        d2 = np.roll(v, -2, axis=0) - np.roll(v, -1, axis=0)
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        cross = cross[np.abs(cross) > 1e-12]
        return bool(np.all(cross > 0) or np.all(cross < 0))

    # ---------- transformations (return new polygons) ----------
    def transformed(self, matrix: np.ndarray) -> "Polygon":
        return Polygon(T.apply(matrix, self.vertices), self.color, self.name)

    def translate(self, tx: float, ty: float) -> "Polygon":
        return self.transformed(T.translation(tx, ty))

    def rotate(self, angle_deg: float, center: tuple[float, float] | None = None) -> "Polygon":
        return self.transformed(T.rotation(angle_deg, center or self.centroid()))

    def scale(self, sx: float, sy: float | None = None,
              center: tuple[float, float] | None = None) -> "Polygon":
        return self.transformed(T.scaling(sx, sy, center or self.centroid()))

    def with_color(self, color: Color) -> "Polygon":
        return Polygon(self.vertices, color, self.name)

    def copy(self) -> "Polygon":
        return Polygon(self.vertices.copy(), self.color, self.name)

    def __len__(self) -> int:
        return len(self.vertices)

    def __repr__(self) -> str:
        pts = ", ".join(f"({x:g}, {y:g})" for x, y in self.vertices)
        return f"Polygon(name={self.name!r}, color={self.color}, vertices=[{pts}])"

    # ---------- factories ----------
    @classmethod
    def triangle(cls, p0, p1, p2, color: Color = (255, 0, 0)) -> "Polygon":
        return cls([p0, p1, p2], color, "triangle")

    @classmethod
    def rectangle(cls, x: float, y: float, w: float, h: float,
                  color: Color = (0, 160, 255)) -> "Polygon":
        return cls([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], color, "rectangle")

    @classmethod
    def regular(cls, n: int, cx: float, cy: float, radius: float, rotation_deg: float = -90.0,
                color: Color = (0, 200, 100), name: str | None = None) -> "Polygon":
        if n < 3:
            raise ValueError("n must be >= 3")
        a0 = math.radians(rotation_deg)
        pts = [(cx + radius * math.cos(a0 + 2 * math.pi * i / n),
                cy + radius * math.sin(a0 + 2 * math.pi * i / n)) for i in range(n)]
        default = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 8: "octagon"}
        return cls(pts, color, name or default.get(n, f"{n}-gon"))

    @classmethod
    def star(cls, cx: float, cy: float, r_outer: float, r_inner: float, points: int = 5,
             color: Color = (255, 200, 0)) -> "Polygon":
        """Concave star (alternating outer/inner vertices)."""
        pts = []
        for i in range(2 * points):
            r = r_outer if i % 2 == 0 else r_inner
            a = -math.pi / 2 + math.pi * i / points
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return cls(pts, color, "star")


class DepthPolygon(Polygon):
    """A projected 3D face: a normal 2D polygon plus its depth plane 1/z = a*px + b*py + c.

    The scan-line algorithm fills it exactly like any polygon; the only
    difference is that each pixel of a span passes a Z-buffer test.
    """

    def __init__(self, vertices, color, name, depth_plane, face_index: int = 0,
                 object_name: str = "", face_count: int = 0, depth: float = 0.0):
        super().__init__(vertices, color, name)
        self.depth_plane = tuple(float(v) for v in depth_plane)
        self.face_index = face_index
        self.object_name = object_name
        self.face_count = face_count
        self.depth = depth

    def transformed(self, matrix: np.ndarray) -> "Polygon":
        return Polygon(T.apply(matrix, self.vertices), self.color, self.name)
