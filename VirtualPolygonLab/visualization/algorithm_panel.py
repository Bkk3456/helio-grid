"""Algorithm inspector (right sidebar): explains what the scan-line algorithm is doing.

  * the six stages of one scan-line as pseudo-code, current stage highlighted
  * a plain-language explanation of the current step with the real numbers
  * the Active Edge Table (x, y_max, 1/m, new/out status)
  * intersections and spans of the current row
  * the Global Edge Table buckets, next bucket highlighted
  * a colour legend for the 3D visuals
"""
from __future__ import annotations

from ui.widgets import Theme, panel, section, text

PHASES = [
    ("GET -> AET", "move edges whose bucket is y into the AET"),
    ("Remove", "drop edges with y_max <= y"),
    ("Sort", "order the AET by current x"),
    ("Intersect", "x where scan-line y+0.5 crosses each edge"),
    ("Fill", "pair x's (even-odd) and fill the spans"),
    ("Advance", "x += 1/m for every edge, y += 1"),
]


def _rgb01(color) -> tuple:
    c = list(color)
    if any(v > 1 for v in c[:3]):
        c = [v / 255 for v in c[:3]] + [1]
    return tuple(c[:3]) + (c[3] if len(c) > 3 else 1,)


class AlgorithmInspector:
    def __init__(self, app, theme: Theme):
        self.app, self.t = app, theme
        L = theme.L
        self.L = L
        w = L.right_width
        h = 2 - L.top_height - L.bottom_height
        pad = L.padding
        iw = w - 2 * pad
        self.root = panel(app.a2dTopRight, -w, -L.top_height, w, h, theme["panel"], interactive=True)
        panel(self.root, 0, 0, 0.003, h, theme["divider"])
        x = pad
        z = -pad
        ts, sm = L.text, L.small_text

        z = section(self.root, theme, "Scan-line algorithm", x, z, iw)
        self.ctx_swatch = panel(self.root, x, z - 0.004, 0.022, ts * 0.9, (1, 1, 1, 1))
        self.ctx = text(self.root, "", x + 0.035, z, ts, theme["text"])
        self.ctx_right = text(self.root, "", x + iw, z, ts, theme["accent"], "right")
        z -= ts * 1.6

        # pseudo-code card
        lh = sm * 1.62
        card_h = lh * len(PHASES) + pad * 0.6
        panel(self.root, x, z, iw, card_h, theme["card"])
        self.phase_bars, self.phase_num, self.phase_name, self.phase_desc = [], [], [], []
        for i, (name, desc) in enumerate(PHASES):
            rz = z - pad * 0.3 - i * lh
            bar = panel(self.root, x, rz, iw, lh, theme["highlight_row"])
            bar.hide()
            self.phase_bars.append(bar)
            self.phase_num.append(text(self.root, str(i + 1), x + 0.02, rz - lh * 0.18, sm, theme["text_dim"]))
            self.phase_name.append(text(self.root, name, x + 0.06, rz - lh * 0.18, sm, theme["text"]))
            self.phase_desc.append(text(self.root, desc, x + 0.25, rz - lh * 0.18, sm * 0.88, theme["text_dim"]))
        z -= card_h + L.gap

        # explanation card
        exp_h = sm * 1.35 * 4 + pad * 0.6
        panel(self.root, x, z, iw, exp_h, theme["card"])
        panel(self.root, x, z, 0.006, exp_h, theme["accent"])
        self.explain = text(self.root, "", x + 0.025, z - pad * 0.35, sm, theme["text"],
                            wrap_width=iw - 0.045)
        z -= exp_h + L.gap * 1.6

        # AET table
        z = section(self.root, theme, "Active Edge Table", x, z, iw)
        self.cols = [x + 0.01, x + 0.2, x + 0.38, x + iw - 0.01]
        for cx, label, al in zip(self.cols, ("x", "y_max", "1/m", "status"),
                                 ("left", "left", "left", "right")):
            text(self.root, label, cx, z, sm, theme["text_dim"], al)
        z -= sm * 1.5
        self.aet_rows = []
        rh = sm * 1.38
        for i in range(L.aet_rows):
            rz = z - i * rh
            bar = panel(self.root, x, rz + rh * 0.12, iw, rh, theme["card"])
            if i % 2:
                bar.hide()
            cells = [text(self.root, "", cx, rz, sm, theme["text"], al)
                     for cx, al in zip(self.cols, ("left", "left", "left", "right"))]
            self.aet_rows.append(cells)
        z -= L.aet_rows * rh + L.gap * 0.6
        self.xs_line = text(self.root, "", x, z, sm, theme["text"], wrap_width=iw)
        z -= sm * 1.45
        self.span_line = text(self.root, "", x, z, sm, theme["text"], wrap_width=iw)
        z -= sm * 1.9

        # GET buckets
        z = section(self.root, theme, "Global Edge Table", x, z, iw)
        self.get_title = text(self.root, "", x + iw, z + L.header_text * 1.45 + L.gap * 1.2,
                              L.header_text, theme["text_dim"], "right")
        self.get_rows = [text(self.root, "", x + 0.01, z - i * sm * 1.38, sm, theme["text"])
                         for i in range(L.get_rows)]
        z -= L.get_rows * sm * 1.38 + L.gap

        # legend
        c = app.cfg.colors
        items = [("scan-line", c.beam, True), ("active edge", c.active_edge, False),
                 ("new edge", c.edge_added, False), ("removed edge", c.edge_removed, False),
                 ("intersection", c.intersection, False), ("next row", c.next_row, False)]
        cw = iw / 3
        for i, (label, col, beam) in enumerate(items):
            r, cc = divmod(i, 3)
            lx, lz = x + cc * cw, z - r * sm * 1.5
            col = _rgb01(col)
            if beam:
                col = (1, 1, 1, 0.7)
            panel(self.root, lx, lz - sm * 0.2, 0.03, sm * 0.55, col)
            text(self.root, label, lx + 0.04, lz, sm * 0.85, theme["text_dim"])

    # ------------------------------------------------------------------ update
    def update(self, d: dict) -> None:
        t = self.t
        self.ctx.setText(d.get("context", ""))
        self.ctx_right.setText(d.get("context_right", ""))
        sw = d.get("swatch")
        if sw is None:
            self.ctx_swatch.hide()
        else:
            self.ctx_swatch.show()
            self.ctx_swatch["frameColor"] = _rgb01(sw)

        phase = d.get("phase")          # None, 0..5, or "all"
        for i in range(len(PHASES)):
            on = phase == i or phase == "all"
            self.phase_bars[i].show() if on and phase != "all" else self.phase_bars[i].hide()
            fg = t["accent"] if on else t["text"]
            self.phase_name[i].setFg(fg if phase is not None else t["text_dim"])
            self.phase_num[i].setFg(t["accent"] if on else t["text_dim"])

        self.explain.setText(d.get("explain", ""))

        rows = d.get("aet", [])
        for i, cells in enumerate(self.aet_rows):
            if i < len(rows):
                x, ymax, inv, status = rows[i]
                color = {"new": t["success"], "out": t["danger"]}.get(status, t["text"])
                for cell, val in zip(cells, (x, ymax, inv, status)):
                    cell.setText(val)
                    cell.setFg(color)
            else:
                for cell in cells:
                    cell.setText("")
        if not rows:
            self.aet_rows[0][0].setText(d.get("aet_empty", "(empty)"))
            self.aet_rows[0][0].setFg(t["text_dim"])
        self.xs_line.setText(d.get("xs", ""))
        self.span_line.setText(d.get("spans", ""))

        self.get_title.setText(d.get("get_title", ""))
        buckets = d.get("get", [])
        for i, row in enumerate(self.get_rows):
            if i < len(buckets):
                label, hot = buckets[i]
                row.setText(label)
                row.setFg(t["accent"] if hot else t["text"])
            else:
                row.setText("")
