"""RasterSession: run the scan-line algorithm one row at a time over a queue of polygons.

Used by the virtual lab (play / pause / step) and fully testable without any 3D code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .edge_table import GlobalEdgeTable, build_edges
from .framebuffer import Framebuffer
from .polygon import Polygon
from .rasterizer import ScanlineStep, fill_polygon_span, rasterize_vectorized, scanline_steps


@dataclass
class GETInfo:
    edges: int
    y_first: int
    y_last: int          # exclusive
    buckets: dict[int, int]  # scan-line -> number of edges starting there


@dataclass
class SessionEvent:
    polygon_index: int
    polygon: Polygon
    step: ScanlineStep
    get_info: GETInfo
    first_row: bool


class RasterSession:
    def __init__(self, polygons: list[Polygon], framebuffer: Framebuffer, clear: bool = True):
        self.polygons = list(polygons)
        self.fb = framebuffer
        if clear:
            self.fb.clear()
        self.index = 0
        self._iter: Iterator[ScanlineStep] | None = None
        self._first = False
        self.get_info: GETInfo | None = None
        self.last_event: SessionEvent | None = None
        self.rows_done = 0
        self.pixels_done = 0
        self.last_written = 0
        self.done = not self.polygons
        self.total_rows = sum(self._visible_rows(p) for p in self.polygons)

    def _visible_rows(self, poly: Polygon) -> int:
        get = GlobalEdgeTable(build_edges(poly.vertices))
        if get.is_empty():
            return 0
        return max(0, min(get.y_max, self.fb.height) - max(get.y_min, 0))

    @property
    def progress(self) -> float:
        return 1.0 if self.done or not self.total_rows else self.rows_done / self.total_rows

    # ---------- state ----------
    @property
    def current_polygon(self) -> Polygon | None:
        return self.polygons[self.index] if self.index < len(self.polygons) else None

    def _start_polygon(self) -> None:
        poly = self.polygons[self.index]
        get = GlobalEdgeTable(build_edges(poly.vertices))
        self.get_info = GETInfo(len(get), get.y_min, get.y_max,
                                {y: len(b) for y, b in get.rows()})
        self._iter = scanline_steps(poly, self.fb.width, self.fb.height)
        self._first = True

    # ---------- stepping ----------
    def fill(self, ev: SessionEvent) -> int:
        """Write an event's spans into the framebuffer (used when step(fill=False))."""
        n = 0
        for x0, x1 in ev.step.spans:
            n += fill_polygon_span(self.fb, ev.polygon, ev.step.y, x0, x1, ev.polygon.color)
        self.pixels_done += n
        self.last_written = n   # < span pixels when the Z-buffer rejected some (3D faces)
        return n

    def step(self, fill: bool = True) -> SessionEvent | None:
        """Process one scan-line. Returns None once every polygon is finished.

        fill=False computes the row but leaves the pixel write to the caller
        (the lab's phase-by-phase mode writes pixels only in the 'fill' phase).
        """
        while not self.done:
            if self._iter is None:
                self._start_polygon()
            try:
                st = next(self._iter)
            except StopIteration:
                self._iter = None
                self.index += 1
                if self.index >= len(self.polygons):
                    self.done = True
                continue
            poly = self.polygons[self.index]
            ev = SessionEvent(self.index, poly, st, self.get_info, self._first)
            if fill:
                self.fill(ev)
            self.rows_done += 1
            self._first = False
            self.last_event = ev
            return ev
        return None

    def finish_polygon(self) -> SessionEvent | None:
        """Run the current polygon to its last row."""
        start = self.index
        ev = None
        while not self.done and self.index == start:
            nxt = self.step()
            if nxt is None or nxt.polygon_index != start:
                return nxt or ev
            ev = nxt
        return ev

    def run_to_end(self) -> None:
        while self.step() is not None:
            pass


def render_instant(polygons: list[Polygon], fb: Framebuffer, clear: bool = True) -> int:
    """Vectorized one-shot render of every polygon. Returns pixels written."""
    if clear:
        fb.clear()
    return sum(rasterize_vectorized(p, fb).pixels for p in polygons)
