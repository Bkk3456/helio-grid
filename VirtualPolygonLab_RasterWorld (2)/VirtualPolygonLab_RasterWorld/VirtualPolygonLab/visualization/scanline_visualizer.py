"""Scan-line visualizer: draws the algorithm state on the workbench.

Row mode (phase=None) shows everything for the row at once. Phase mode shows
one of the six stages of a scan-line:

  0 GET -> AET  new edges glow green
  1 Remove      edges that reached y_max flash red
  2 Sort        AET edges numbered in x order
  3 Intersect   diamonds + x values where the beam crosses each edge
  4 Fill        spans light up (the pixels are written in this phase)
  5 Advance     ghost markers show where each edge crosses the next row (x += 1/m)
"""
from __future__ import annotations

from virtual_lab.geometry import make_box, make_lines, make_quad, make_text

PHASE_TITLES = ["Move GET edges into the AET", "Remove finished edges", "Sort the AET by x",
                "Find the intersections", "Pair and fill the spans", "Advance to the next row"]


def edge_key(edge: dict) -> tuple:
    return tuple(round(c, 4) for c in (*edge["p0"], *edge["p1"]))


class ScanlineVisualizer:
    def __init__(self, workbench, cfg):
        self.wb = workbench
        self.colors = cfg.colors

    def clear(self) -> None:
        self.wb.clear_viz()

    # ------------------------------------------------------------------ pieces
    def _beam(self, y: float, color, thin: bool = False) -> None:
        wb = self.wb
        row_h = wb.board_height / wb.H
        h = max(row_h * (0.35 if thin else 1.0), wb.board_height * 0.004)
        beam = make_quad("beam", wb.board_width * 1.04, h, color)
        beam.setLightOff()
        beam.reparentTo(wb.viz)
        beam.setPos(wb.to_local(wb.W / 2, y, "viz"))

    def _edges(self, edges: list[dict], color, thickness: float) -> None:
        if edges:
            segs = [[self.wb.to_local(*e["p0"], "viz"), self.wb.to_local(*e["p1"], "viz")] for e in edges]
            make_lines("edges", segs, color, thickness=thickness).reparentTo(self.wb.viz)

    def _marker(self, x: float, y: float, color, scale: float = 1.0) -> None:
        wb = self.wb
        size = max(wb.pixel_size * 0.8, wb.board_width * 0.013) * scale
        m = make_box("marker", size, size * 0.4, size, color)
        m.setLightOff()
        m.reparentTo(wb.viz)
        m.setPos(wb.to_local(x, y, "handles"))
        m.setR(45)

    def _label(self, x: float, y: float, s: str, color, above: bool = True) -> None:
        wb = self.wb
        p = wb.to_local(x, y, "handles")
        dz = max(wb.pixel_size, wb.board_width * 0.014) * (1.6 if above else -2.4)
        make_text(wb.viz, s, (p.x, p.y - 0.002, p.z + dz), self.label_scale, color)

    @property
    def label_scale(self) -> float:
        return max(self.wb.board_width * 0.016, 0.08)

    def _spans(self, spans, y: float) -> None:
        wb = self.wb
        row_h = wb.board_height / wb.H
        for x0, x1 in spans:
            a, b = wb.to_local(x0, y, "viz"), wb.to_local(x1, y, "viz")
            bar = make_quad("span", b.x - a.x, row_h, self.colors.span)
            bar.setLightOff()
            bar.reparentTo(wb.viz)
            bar.setPos((a.x + b.x) / 2, a.y - 0.002, a.z)

    def _caption(self, s: str) -> None:
        wb = self.wb
        make_text(wb.viz, s, (0, -0.03, -wb.board_height / 2 - wb.board_width * 0.02 - 0.42),
                  0.17, self.colors.caption)

    def _row_label(self, y: int) -> None:
        wb = self.wb
        left = wb.to_local(0, y + 0.5, "viz")
        make_text(wb.viz, f"y = {y}", (left.x - wb.board_width * 0.06, left.y, left.z - 0.04),
                  0.13, self.colors.active_edge, align="right")

    # ------------------------------------------------------------------ main
    def show(self, step, phase: int | None = None, prev_edges: list[dict] | None = None,
             added: set | None = None, removed: list[dict] | None = None) -> None:
        wb = self.wb
        wb.clear_viz()
        c = self.colors
        y = step.y
        yc = y + 0.5
        cur = step.active_edges
        added = added or set()
        removed = removed or []
        many = len(step.intersections) <= 10

        self._beam(yc, c.beam)
        self._row_label(y)

        if phase is None:
            self._edges(cur, c.active_edge, 4.0)
            self._edges([e for e in cur if edge_key(e) in added], c.edge_added, 5.0)
            for x in step.intersections:
                self._marker(x, yc, c.intersection)
            self._spans(step.spans, yc)
            self._caption(f"Row {y}   |   {len(cur)} active edges   |   "
                          f"{sum(b - a for a, b in step.spans)} pixels filled")
            return

        if phase == 0:
            keep = [e for e in (prev_edges or []) if edge_key(e) not in added]
            self._edges(keep, c.active_edge, 3.0)
            self._edges([e for e in cur if edge_key(e) in added], c.edge_added, 6.0)
        elif phase == 1:
            self._edges(cur, c.active_edge, 3.0)
            self._edges(removed, c.edge_removed, 6.0)
        else:
            self._edges(cur, c.active_edge, 4.0)

        if phase == 2:
            for i, x in enumerate(step.intersections):
                self._marker(x, yc, c.active_edge, 0.6)
                if many:
                    self._label(x, yc, str(i + 1), c.active_edge)
        elif phase >= 3:
            for x in step.intersections:
                self._marker(x, yc, c.intersection)
            if phase == 3 and many:
                for x in step.intersections:
                    self._label(x, yc, f"{x:.1f}", c.intersection)
        if phase == 4:
            self._spans(step.spans, yc)
        if phase == 5:
            self._beam(yc + 1, c.next_row, thin=True)
            nxt = []
            for e in cur:
                if e["y_max"] > y + 1:
                    nx = e["x"] + e["inv_slope"]
                    self._marker(nx, yc + 1, c.next_row, 0.7)
                    nxt.append([wb.to_local(e["x"], yc, "viz"), wb.to_local(nx, yc + 1, "viz")])
            if nxt:
                make_lines("advance", nxt, c.next_row, thickness=2.5).reparentTo(wb.viz)
        self._caption(f"Row {y}   |   Phase {phase + 1} of 6   |   {PHASE_TITLES[phase]}")
