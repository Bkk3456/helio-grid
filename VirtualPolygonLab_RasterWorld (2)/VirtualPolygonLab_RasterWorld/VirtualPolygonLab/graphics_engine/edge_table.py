"""Edge Table module: Global Edge Table (GET) and Active Edge Table (AET).

Sampling convention (top-left rule, pixel centres):
  * scan-line y is sampled at height y + 0.5
  * an edge from y_low to y_high is active on scan-lines y where
        y_low <= y + 0.5 < y_high
    -> y_start = ceil(y_low - 0.5), y_end = ceil(y_high - 0.5)  (end exclusive)
  * horizontal edges are never active and are skipped

This half-open rule means shared vertices are counted exactly once and
two polygons sharing an edge neither overlap nor leave a gap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Edge:
    y_start: int            # first scan-line where the edge is active (inclusive)
    y_end: int              # scan-line where it stops being active (exclusive) = "y_max"
    x_start: float          # x where the edge crosses scan-line y_start (at y_start + 0.5)
    inv_slope: float        # dx/dy, added to x for every scan-line step
    p0: tuple[float, float] = field(default=(0.0, 0.0))  # upper endpoint (for display)
    p1: tuple[float, float] = field(default=(0.0, 0.0))  # lower endpoint (for display)
    steps: int = 0          # scan-lines advanced since y_start

    @property
    def x(self) -> float:
        """Current intersection x.

        Incremental update x_k = x_start + k * (1/m). Using the step counter
        instead of repeated `x += 1/m` keeps the same incremental idea while
        avoiding floating-point drift on tall edges.
        """
        return self.x_start + self.steps * self.inv_slope

    def advance(self) -> None:
        self.steps += 1

    def snapshot(self) -> dict:
        return {"x": self.x, "y_max": self.y_end, "inv_slope": self.inv_slope,
                "p0": self.p0, "p1": self.p1}


def build_edges(vertices: np.ndarray) -> list[Edge]:
    """Extract non-horizontal edges that cover at least one scan-line."""
    edges: list[Edge] = []
    n = len(vertices)
    for i in range(n):
        xa, ya = float(vertices[i][0]), float(vertices[i][1])
        xb, yb = float(vertices[(i + 1) % n][0]), float(vertices[(i + 1) % n][1])
        if ya == yb:
            continue  # horizontal edge: handled implicitly by its neighbours
        if ya > yb:
            xa, ya, xb, yb = xb, yb, xa, ya
        y_start = math.ceil(ya - 0.5)
        y_end = math.ceil(yb - 0.5)
        if y_start >= y_end:
            continue  # edge lies between two scan-line centres
        inv_slope = (xb - xa) / (yb - ya)
        x_start = xa + (y_start + 0.5 - ya) * inv_slope
        edges.append(Edge(y_start, y_end, x_start, inv_slope, (xa, ya), (xb, yb)))
    return edges


class GlobalEdgeTable:
    """Edges bucketed by the scan-line on which they become active."""

    def __init__(self, edges: list[Edge]):
        self.buckets: dict[int, list[Edge]] = {}
        for e in edges:
            self.buckets.setdefault(e.y_start, []).append(e)
        for bucket in self.buckets.values():
            bucket.sort(key=lambda e: (e.x_start, e.inv_slope))
        self.edge_count = len(edges)

    @classmethod
    def from_vertices(cls, vertices: np.ndarray) -> "GlobalEdgeTable":
        return cls(build_edges(vertices))

    def is_empty(self) -> bool:
        return self.edge_count == 0

    @property
    def y_min(self) -> int:
        return min(self.buckets) if self.buckets else 0

    @property
    def y_max(self) -> int:
        """Exclusive upper bound of all active scan-lines."""
        return max(e.y_end for b in self.buckets.values() for e in b) if self.buckets else 0

    def edges_starting_at(self, y: int) -> list[Edge]:
        return self.buckets.get(y, [])

    def rows(self) -> list[tuple[int, list[Edge]]]:
        return sorted(self.buckets.items())

    def __len__(self) -> int:
        return self.edge_count


class ActiveEdgeTable:
    """Edges crossing the current scan-line, kept sorted by x."""

    def __init__(self):
        self.edges: list[Edge] = []

    def add(self, new_edges: list[Edge]) -> int:
        self.edges.extend(new_edges)
        return len(new_edges)

    def remove_finished(self, y: int) -> int:
        before = len(self.edges)
        self.edges = [e for e in self.edges if e.y_end > y]
        return before - len(self.edges)

    def sort(self) -> None:
        self.edges.sort(key=lambda e: (e.x, e.inv_slope))

    def intersections(self) -> list[float]:
        return [e.x for e in self.edges]

    def advance(self) -> None:
        for e in self.edges:
            e.advance()

    def snapshot(self) -> list[dict]:
        return [e.snapshot() for e in self.edges]

    def __len__(self) -> int:
        return len(self.edges)
