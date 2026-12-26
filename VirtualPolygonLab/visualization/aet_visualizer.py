"""AET visualizer: a floating 3D table next to the workbench listing the Active Edge Table.

Rows that joined the AET on this scan-line are highlighted, edges that just
left it are shown struck out, so the GET -> AET -> removal life-cycle is visible.
"""
from __future__ import annotations

from virtual_lab.geometry import make_quad, make_text


from visualization.scanline_visualizer import edge_key as _key


class AETVisualizer:
    def __init__(self, workbench, cfg):
        self.wb = workbench
        self.cfg = cfg.lab.aet_panel
        self.colors = cfg.colors
        self.card = cfg.theme.card
        self.root = workbench.root.attachNewNode("aet_panel")
        self.prev: dict[tuple, dict] = {}
        self.reposition()

    def reposition(self) -> None:
        ox, oy, oz = self.cfg.offset
        self.root.setPos(self.wb.board_width / 2 + ox, oy, oz)
        self.root.setH(self.cfg.heading)

    def reset(self) -> None:
        self.prev = {}
        self.root.getChildren().detach()

    def _row(self, z: float, cells: list[str], color, card=None) -> None:
        s = self.cfg.text_scale
        widths = (0.0, 1.1, 2.0)
        for x, text in zip(widths, cells):
            make_text(self.root, text, (x - 1.4, -0.02, z), s, color, align="left", card=card)

    def show(self, step, get_info, polygon_name: str, first_row: bool) -> None:
        if first_row:
            self.prev = {}
        self.root.getChildren().detach()
        c = self.colors
        rh = self.cfg.row_height
        bg = make_quad("aet_bg", 3.6, rh * (self.cfg.max_rows + 7), self.card)
        bg.setLightOff()
        bg.reparentTo(self.root)
        bg.setPos(0, 0.01, -rh * (self.cfg.max_rows + 7) / 2 + rh)

        make_text(self.root, self.cfg.label, (0, -0.02, 0.2), self.cfg.text_scale * 1.15, c.label)
        make_text(self.root, f"{polygon_name}   scan-line y = {step.y}", (0, -0.02, -0.12),
                  self.cfg.text_scale * 0.85, c.active_edge)
        z = -0.12 - rh
        self._row(z, ["x", "y_max", "1/m"], c.label)
        z -= rh

        current = {_key(e): e for e in step.active_edges}
        rows = 0
        for e in step.active_edges:
            if rows >= self.cfg.max_rows:
                break
            added = _key(e) not in self.prev
            self._row(z, [f"{e['x']:.2f}", f"{e['y_max']}", f"{e['inv_slope']:+.3f}"],
                      c.aet_added if added else c.aet_text)
            z -= rh
            rows += 1
        for k, e in self.prev.items():
            if k not in current and rows < self.cfg.max_rows:
                self._row(z, ["removed", f"{e['y_max']}", f"{e['inv_slope']:+.3f}"], c.aet_removed)
                z -= rh
                rows += 1
        if not step.active_edges:
            self._row(z, ["(empty)", "", ""], c.aet_text)
            z -= rh

        z -= rh * 0.5
        s = self.cfg.text_scale * 0.8
        lines = [f"GET: {get_info.edges} edges, rows {get_info.y_first}-{get_info.y_last - 1}",
                 "x: " + "  ".join(f"{x:.1f}" for x in step.intersections),
                 "spans: " + " ".join(f"[{a},{b})" for a, b in step.spans)]
        for line in lines:
            make_text(self.root, line, (-1.4, -0.02, z), s, c.aet_text, align="left")
            z -= rh * 0.8
        self.prev = current
