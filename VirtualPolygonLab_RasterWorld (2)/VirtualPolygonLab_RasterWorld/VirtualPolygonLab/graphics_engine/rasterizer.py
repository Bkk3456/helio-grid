"""Rasterizer module: coordinates GET/AET scan-line filling into a framebuffer.

Three entry points:
  * scanline_steps(...)      generator yielding one ScanlineStep per row
                             (the data Phase 2's visualizer will animate)
  * rasterize(...)           classic GET/AET scan-line fill (row by row)
  * rasterize_vectorized(...) same result, all rows at once with NumPy
                             (SIMD-style: intersections, sorting and even-odd
                             pairing for every row are whole-array operations;
                             each span is then one contiguous slice write)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

from .clipping import clip_polygon
from .edge_table import ActiveEdgeTable, GlobalEdgeTable, build_edges
from .framebuffer import Framebuffer
from .polygon import Polygon
from .scanline import compute_spans


def fill_polygon_span(fb: Framebuffer, poly: Polygon, y: int, x0: int, x1: int, color) -> int:
    """Write one span: plain fill for 2D polygons, Z-buffer tested for projected 3D faces."""
    plane = getattr(poly, "depth_plane", None)
    if plane is None:
        return fb.fill_span(y, x0, x1, color)
    return fb.fill_span_depth(y, x0, x1, color, plane)


@dataclass
class ScanlineStep:
    y: int
    added: int                          # edges moved GET -> AET on this row
    removed: int                        # edges dropped from the AET on this row
    active_edges: list[dict]            # AET snapshot (sorted by x)
    intersections: list[float]          # sorted x intersections
    spans: list[tuple[int, int]]        # filled pixel ranges [x_start, x_end)

    @property
    def pixels(self) -> int:
        return sum(b - a for a, b in self.spans)


@dataclass
class RasterStats:
    edges: int = 0
    scanlines: int = 0
    spans: int = 0
    pixels: int = 0
    method: str = "scanline"
    extra: dict = field(default_factory=dict)


def scanline_steps(polygon: Polygon, width: int, height: int) -> Iterator[ScanlineStep]:
    """Run the GET/AET algorithm and yield the state of every visible scan-line."""
    get = GlobalEdgeTable(build_edges(polygon.vertices))
    if get.is_empty():
        return
    y0 = max(get.y_min, 0)
    y1 = min(get.y_max, height)
    if y0 >= y1:
        return

    aet = ActiveEdgeTable()
    # Edges that started above the viewport: enter the AET already advanced.
    for y, bucket in get.rows():
        if y >= y0:
            break
        for e in bucket:
            if e.y_end > y0:
                e.steps = y0 - e.y_start
                aet.edges.append(e)

    for y in range(y0, y1):
        added = aet.add(get.edges_starting_at(y))      # 1. GET -> AET
        removed = aet.remove_finished(y)               # 2. drop edges with y_max <= y
        aet.sort()                                     # 3. keep AET sorted by x
        xs = aet.intersections()                       # 4. scan-line / edge intersections
        spans = compute_spans(xs, width)               # 5-6. pair (even-odd) -> pixel spans
        yield ScanlineStep(y, added, removed, aet.snapshot(), xs, spans)
        aet.advance()                                  # 7. x += 1/m for next scan-line


def _prepare(polygon: Polygon, fb: Framebuffer, clip: bool) -> Polygon | None:
    return clip_polygon(polygon, fb.width, fb.height) if clip else polygon


def rasterize(polygon: Polygon, fb: Framebuffer, color=None, clip: bool = False) -> RasterStats:
    """Fill `polygon` into `fb` using the classic GET/AET scan-line algorithm."""
    poly = _prepare(polygon, fb, clip)
    color = color or polygon.color
    stats = RasterStats(method="scanline")
    if poly is None:
        return stats
    stats.edges = len(build_edges(poly.vertices))
    for step in scanline_steps(poly, fb.width, fb.height):
        stats.scanlines += 1
        for x0, x1 in step.spans:
            stats.pixels += fill_polygon_span(fb, poly, step.y, x0, x1, color)
            stats.spans += 1
    return stats


def rasterize_vectorized(polygon: Polygon, fb: Framebuffer, color=None, clip: bool = False) -> RasterStats:
    """Same output as `rasterize`, but processes every scan-line at once.

    Rows x Edges intersection matrix -> sort along each row -> pair columns
    (0,1),(2,3)... -> pixel ranges via ceil(x - 0.5) -> one slice write per span.
    """
    poly = _prepare(polygon, fb, clip)
    color = np.asarray(color or polygon.color, dtype=np.uint8)
    plane = getattr(polygon, "depth_plane", None)
    stats = RasterStats(method="vectorized")
    if poly is None:
        return stats
    W, H = fb.width, fb.height

    v = poly.vertices
    xa, ya = v[:, 0], v[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    swap = ya > yb
    x_lo = np.where(swap, xb, xa); y_lo = np.where(swap, yb, ya)
    x_hi = np.where(swap, xa, xb); y_hi = np.where(swap, ya, yb)
    y_start = np.ceil(y_lo - 0.5).astype(np.int64)
    y_end = np.ceil(y_hi - 0.5).astype(np.int64)
    keep = (y_lo != y_hi) & (y_start < y_end)
    if not keep.any():
        return stats
    x_lo, y_lo, x_hi, y_hi = x_lo[keep], y_lo[keep], x_hi[keep], y_hi[keep]
    y_start, y_end = y_start[keep], y_end[keep]
    inv_slope = (x_hi - x_lo) / (y_hi - y_lo)
    x_start = x_lo + (y_start + 0.5 - y_lo) * inv_slope
    stats.edges = int(keep.sum())

    Y0, Y1 = max(int(y_start.min()), 0), min(int(y_end.max()), H)
    if Y0 >= Y1:
        return stats
    rows = np.arange(Y0, Y1, dtype=np.int64)[:, None]               # (R, 1)
    active = (rows >= y_start) & (rows < y_end)                      # (R, E)
    X = x_start + (rows - y_start) * inv_slope                       # (R, E) same arithmetic as AET
    X = np.where(active, X, np.inf)
    X.sort(axis=1)

    E = X.shape[1] - (X.shape[1] % 2)
    left, right = X[:, 0:E:2], X[:, 1:E:2]                           # (R, E/2) even-odd pairs
    valid = np.isfinite(left) & np.isfinite(right)
    r_idx, c_idx = np.nonzero(valid)
    xs = np.clip(np.ceil(left[r_idx, c_idx] - 0.5), 0, W).astype(np.int64)
    xe = np.clip(np.ceil(right[r_idx, c_idx] - 0.5), 0, W).astype(np.int64)
    nonempty = xs < xe
    r_idx, xs, xe = r_idx[nonempty], xs[nonempty], xe[nonempty]

    # Spans from one row never overlap (sorted even-odd pairs), so each one is
    # written as a contiguous slice: a memset-like block copy per span.
    px = fb.pixels
    written = 0
    if plane is None:
        for r, a, b in zip((r_idx + Y0).tolist(), xs.tolist(), xe.tolist()):
            px[r, a:b] = color
        written = int((xe - xs).sum())
    else:
        for r, a, b in zip((r_idx + Y0).tolist(), xs.tolist(), xe.tolist()):
            written += fb.fill_span_depth(r, a, b, color, plane)

    stats.scanlines = int(active.any(axis=1).sum())
    stats.spans = int(len(xs))
    stats.pixels = written
    return stats


def render_scene(polygons: Iterable[Polygon], fb: Framebuffer, method: str = "scanline",
                 clip: bool = False) -> list[RasterStats]:
    """Draw polygons in order (later ones paint over earlier ones)."""
    fn = {"scanline": rasterize, "vectorized": rasterize_vectorized}[method]
    return [fn(p, fb, clip=clip) for p in polygons]
