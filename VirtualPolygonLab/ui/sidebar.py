"""Left sidebar: three tabs - Shapes, Edit, Canvas.

Shapes : preset gallery, draw-your-own, type points, scene list
Edit   : selected polygon - position pad, rotate/scale, colour, vertex list
Canvas : resolution, rasterizer, step size, display toggles, scene file
The sidebar only calls app methods; `sync()` pulls state back from the app.
"""
from __future__ import annotations

from direct.gui.DirectGui import DirectButton, DirectFrame
from direct.gui import DirectGuiGlobals as DGG

from .widgets import Button, Entry, Segmented, Slider, Theme, panel, section, text

MODE_LABELS = {"animated": "GET/AET animated", "instant": "Vectorized instant"}
STEP_LABELS = {"row": "Row", "phase": "Phase"}


def _rgb01(color) -> tuple:
    return tuple(c / 255 for c in color) + (1,)


class Sidebar:
    def __init__(self, app, theme: Theme):
        self.app = app
        self.t = theme
        L = theme.L
        self.L = L
        self.w = L.left_width
        self.h = 2 - L.top_height - L.bottom_height
        self.pad = L.padding
        self.iw = self.w - 2 * self.pad
        self.rh = L.row_height
        self.root = panel(app.a2dTopLeft, 0, -L.top_height, self.w, self.h, theme["panel"],
                          interactive=True)
        panel(self.root, self.w - 0.003, 0, 0.003, self.h, theme["divider"])

        tabs = ["Shapes", "Edit", "Canvas"]
        self.tabs = Segmented(theme, self.root, tabs, self.pad, -self.pad, self.iw, self.rh,
                              self.show_tab, selected="Shapes")
        top = -self.pad - self.rh - L.gap * 2.5
        self.pages = {name: DirectFrame(parent=self.root, frameColor=(0, 0, 0, 0)) for name in tabs}
        self._build_shapes(self.pages["Shapes"], top)
        self._build_edit(self.pages["Edit"], top)
        self._build_canvas(self.pages["Canvas"], top)
        self.show_tab("Shapes")

    # ================================================================ helpers
    def show_tab(self, name: str) -> None:
        self.tabs.select(name)
        for k, page in self.pages.items():
            page.show() if k == name else page.hide()
        self.current_tab = name

    def _row_buttons(self, parent, specs, z, h=None, style_map=None) -> list[Button]:
        h = h or self.rh
        n = len(specs)
        gap = self.L.gap * 0.5
        bw = (self.iw - gap * (n - 1)) / n
        out = []
        for i, (label, cmd) in enumerate(specs):
            style = (style_map or {}).get(label, "default")
            out.append(Button(self.t, parent, label, self.pad + i * (bw + gap), z, bw, h, cmd, style))
        return out

    # ================================================================ Shapes
    def _build_shapes(self, page, z) -> None:
        t, L, a = self.t, self.L, self.app
        x = self.pad
        z = section(page, t, "Preset shapes", x, z, self.iw)
        self.presets = a.preset_names()
        self.preset_page = 0
        cols, rows = L.preset_columns, L.preset_rows
        self.preset_per_page = cols * rows
        gap = L.gap * 0.5
        bw = (self.iw - gap * (cols - 1)) / cols
        bh = self.rh * 0.9
        self.preset_buttons = []
        for i in range(self.preset_per_page):
            r, c = divmod(i, cols)
            b = Button(t, page, "", x + c * (bw + gap), z - r * (bh + gap), bw, bh,
                       command=lambda i=i: self._preset_clicked(i), scale=L.small_text * 1.05)
            self.preset_buttons.append(b)
        z -= rows * (bh + gap)
        self.preset_pager = None
        if len(self.presets) > self.preset_per_page:
            pw = 0.07
            self.preset_prev = Button(t, page, "<", x, z, pw, bh * 0.7, lambda: self._preset_flip(-1), "ghost")
            self.preset_next = Button(t, page, ">", x + self.iw - pw, z, pw, bh * 0.7,
                                      lambda: self._preset_flip(1), "ghost")
            self.preset_pager = text(page, "", x + self.iw / 2, z - 0.012, L.small_text,
                                     t["text_dim"], "center")
            z -= bh * 0.7 + gap
        self._fill_presets()

        z -= L.gap
        z = section(page, t, "Draw your own", x, z, self.iw)
        self.draw_btn = Button(t, page, "Draw on the board", x, z, self.iw, self.rh, a.start_draw)
        z -= self.rh + L.gap * 0.5
        self.close_btn, self.undo_btn, self.cancel_btn = self._row_buttons(
            page, [("Close shape", a.close_draft), ("Undo point", a.undo_point),
                   ("Cancel", a.cancel_draft)], z, self.rh * 0.85)
        z -= self.rh * 0.85 + L.gap * 1.5

        z = section(page, t, "Type points  (canvas pixels)", x, z, self.iw)
        add_w = 0.12
        self.vertex_entry = Entry(t, page, x, z, self.iw - add_w - L.gap * 0.5, self.rh,
                                  "e.g. 10,8; 60,12; 35,50", on_enter=self._typed,
                                  on_focus=a.on_typing)
        Button(t, page, "Add", x + self.iw - add_w, z, add_w, self.rh,
               lambda: self._typed(self.vertex_entry.get()), "accent")
        z -= self.rh + L.gap * 1.5

        z = section(page, t, "Scene", x, z, self.iw)
        self.scene_count = text(page, "", x + self.iw, z + L.header_text * 1.45 + L.gap * 1.2,
                                L.header_text, t["text_dim"], "right")
        self._row_buttons(page, [("Duplicate", a.duplicate), ("Delete", a.delete_selected),
                                 ("Clear all", a.clear_scene)], z, self.rh * 0.75,
                          {"Clear all": "danger"})
        z -= self.rh * 0.75 + L.gap
        self.list_rows = []
        self.list_page = 0
        lh = self.rh * 0.82
        sm = 0.07
        for i in range(L.scene_list_rows):
            rz = z - i * (lh + L.gap * 0.4)
            row = {}
            row["btn"] = Button(t, page, "", x, rz, self.iw - 2 * (sm + L.gap * 0.4), lh,
                                lambda i=i: self._list_select(i), align="left", scale=L.small_text * 1.1)
            row["btn"].btn["text_pos"] = (0.05, row["btn"].btn["text_pos"][1])
            row["swatch"] = panel(page, x + 0.012, rz - lh * 0.25, 0.022, lh * 0.5, (1, 1, 1, 1))
            row["kind"] = text(page, "", x + self.iw - 2 * (sm + L.gap * 0.4) - 0.015,
                               rz - lh / 2 + L.small_text * 0.5, L.small_text * 0.9, t["text_dim"], "right")
            row["vis"] = Button(t, page, "hide", x + self.iw - 2 * sm - L.gap * 0.4, rz, sm, lh,
                                lambda i=i: self._list_vis(i), "ghost", scale=L.small_text * 0.9)
            row["del"] = Button(t, page, "x", x + self.iw - sm, rz, sm, lh,
                                lambda i=i: self._list_delete(i), "danger", scale=L.small_text)
            self.list_rows.append(row)
        self.empty_hint = text(page, "No polygons yet - pick a preset or draw one.",
                               x, z - 0.01, L.small_text, t["text_dim"], wrap_width=self.iw)
        z -= L.scene_list_rows * (lh + L.gap * 0.4)
        pw = 0.07
        self.list_prev = Button(t, page, "<", x, z, pw, lh * 0.7, lambda: self._list_flip(-1), "ghost")
        self.list_next = Button(t, page, ">", x + self.iw - pw, z, pw, lh * 0.7,
                                lambda: self._list_flip(1), "ghost")
        self.list_pager = text(page, "", x + self.iw / 2, z - 0.01, L.small_text, t["text_dim"], "center")

    def _fill_presets(self) -> None:
        start = self.preset_page * self.preset_per_page
        for i, b in enumerate(self.preset_buttons):
            j = start + i
            if j < len(self.presets):
                b.set_text(self.presets[j])
                b.show()
            else:
                b.hide()
        if self.preset_pager is not None:
            pages = (len(self.presets) + self.preset_per_page - 1) // self.preset_per_page
            self.preset_pager.setText(f"{self.preset_page + 1} / {pages}")

    def _preset_flip(self, d: int) -> None:
        pages = (len(self.presets) + self.preset_per_page - 1) // self.preset_per_page
        self.preset_page = (self.preset_page + d) % pages
        self._fill_presets()

    def _preset_clicked(self, i: int) -> None:
        j = self.preset_page * self.preset_per_page + i
        if j < len(self.presets):
            self.app.add_preset(self.presets[j])

    def _typed(self, value: str) -> None:
        if self.app.add_typed(value):
            self.vertex_entry.set("")

    def _list_index(self, i: int) -> int:
        return self.list_page * len(self.list_rows) + i

    def _list_select(self, i: int) -> None:
        self.app.select_index(self._list_index(i))

    def _list_vis(self, i: int) -> None:
        self.app.toggle_visible(self._list_index(i))

    def _list_delete(self, i: int) -> None:
        self.app.delete_index(self._list_index(i))

    def _list_flip(self, d: int) -> None:
        n = len(self.app.scene.polygons)
        pages = max(1, (n + len(self.list_rows) - 1) // len(self.list_rows))
        self.list_page = (self.list_page + d) % pages
        self.sync()

    # ================================================================ Edit
    def _build_edit(self, page, z) -> None:
        t, L, a = self.t, self.L, self.app
        st = a.cfg.transform_steps
        x = self.pad
        self.sel_title = text(page, "", x, z, L.title_text * 0.85, t["text"])
        z -= L.title_text * 1.05
        self.sel_sub = text(page, "", x, z, L.small_text, t["text_dim"], wrap_width=self.iw)
        z -= L.small_text * 2.6

        z = section(page, t, "Position", x, z, self.iw)
        b = self.rh * 0.95
        g = L.gap * 0.5
        pad_x = x
        Button(t, page, "^", pad_x + b + g, z, b, b, lambda: a.move(0, -st.move))
        Button(t, page, "<", pad_x, z - b - g, b, b, lambda: a.move(-st.move, 0))
        Button(t, page, "o", pad_x + b + g, z - b - g, b, b, a.reset_position, "ghost")
        Button(t, page, ">", pad_x + 2 * (b + g), z - b - g, b, b, lambda: a.move(st.move, 0))
        Button(t, page, "v", pad_x + b + g, z - 2 * (b + g), b, b, lambda: a.move(0, st.move))
        rx = pad_x + 3 * (b + g) + L.gap * 2
        self.pos_text = text(page, "", rx, z - b * 0.4, L.text, t["text"])
        text(page, "arrow keys also move;\ndrag on the board", rx, z - b * 1.5, L.small_text * 0.95,
             t["text_dim"])
        z -= 3 * (b + g) + L.gap

        z = section(page, t, "Rotate and scale", x, z, self.iw)
        lw, bw, vw = 0.16, 0.13, 0.2
        for label, minus, plus, attr in (
                ("Rotate", lambda: a.rotate(-st.rotate), lambda: a.rotate(st.rotate), "rot_text"),
                ("Scale", lambda: a.scale(1 / st.scale), lambda: a.scale(st.scale), "scale_text")):
            text(page, label, x, z - self.rh / 2 + L.small_text * 0.55, L.small_text, t["text_dim"])
            Button(t, page, "-", x + lw, z, bw, self.rh * 0.85, minus)
            setattr(self, attr, text(page, "", x + lw + bw + vw / 2, z - self.rh * 0.42 + L.text * 0.5,
                                     L.text, t["text"], "center"))
            Button(t, page, "+", x + lw + bw + vw, z, bw, self.rh * 0.85, plus)
            z -= self.rh * 0.85 + L.gap * 0.6
        self._row_buttons(page, [("Reset transform", a.reset_transform),
                                 ("Bake into vertices", a.bake_transform)], z, self.rh * 0.85)
        z -= self.rh * 0.85 + L.gap * 1.5

        z = section(page, t, "Colour", x, z, self.iw)
        sw = self.rh * 2.4
        self.swatch = panel(page, x, z, sw, sw, (1, 1, 1, 1))
        self.sliders = []
        sh = sw / 3
        for i, ch in enumerate("RGB"):
            s = Slider(t, page, ch, x + sw + L.gap * 1.5, z - i * sh, self.iw - sw - L.gap * 1.5, sh,
                       (0, 255), 128, self._color_changed, label_width=0.05, value_width=0.07)
            self.sliders.append(s)
        z -= sw + L.gap
        pal = a.cfg.palette
        n = len(pal)
        pg = L.gap * 0.4
        pw = (self.iw - pg * (n - 1)) / n
        for i, c in enumerate(pal):
            col = _rgb01(c)
            DirectButton(parent=page, frameSize=(0, pw, -self.rh * 0.5, 0), pos=(x + i * (pw + pg), 0, z),
                         frameColor=(col, col, tuple(min(1, v + 0.15) for v in col[:3]) + (1,), col),
                         relief=DGG.FLAT, command=lambda c=c: a.set_color(tuple(c)), clickSound=None,
                         rolloverSound=None)
        z -= self.rh * 0.5 + L.gap * 1.5

        z = section(page, t, "Vertices  (canvas pixels)", x, z, self.iw)
        self.vertex_lines = []
        for i in range(6):
            row = [text(page, "", x + c * self.iw / 2, z - i * L.small_text * 1.45, L.small_text,
                        t["text"]) for c in range(2)]
            self.vertex_lines.append(row)
        self.vertex_more = text(page, "", x, z - 6 * L.small_text * 1.45, L.small_text, t["text_dim"])

    def _color_changed(self, _value=None) -> None:
        self.app.set_color(tuple(int(s.value) for s in self.sliders))

    # ================================================================ Canvas
    def _build_canvas(self, page, z) -> None:
        t, L, a = self.t, self.L, self.app
        x = self.pad
        z = section(page, t, "Resolution", x, z, self.iw)
        self.res_labels = {f"{w} x {h}": (w, h) for w, h in a.cfg.canvas.resolutions}
        self.res_seg = Segmented(t, page, list(self.res_labels), x, z, self.iw, self.rh * 0.85,
                                 lambda lbl: a.set_resolution(*self.res_labels[lbl]), columns=3,
                                 scale=L.small_text * 1.05)
        z -= self.res_seg.height + L.gap * 1.5

        z = section(page, t, "Rasterizer", x, z, self.iw)
        self.mode_seg = Segmented(t, page, list(MODE_LABELS.values()), x, z, self.iw, self.rh * 0.85,
                                  lambda lbl: a.set_mode({v: k for k, v in MODE_LABELS.items()}[lbl]),
                                  scale=L.small_text * 1.05)
        z -= self.rh * 0.85 + L.gap * 1.5

        z = section(page, t, "Animation step", x, z, self.iw)
        self.step_seg = Segmented(t, page, list(STEP_LABELS.values()), x, z, self.iw, self.rh * 0.85,
                                  lambda lbl: a.set_granularity({v: k for k, v in STEP_LABELS.items()}[lbl]))
        z -= self.rh * 0.85 + L.gap * 0.6
        text(page, "Row: one scan-line per step.  Phase: the six stages of every scan-line, "
                   "one at a time.", x, z, L.small_text * 0.95, t["text_dim"], wrap_width=self.iw)
        z -= L.small_text * 2.8 + L.gap

        z = section(page, t, "Display", x, z, self.iw)
        gap = L.gap * 0.5
        bw = (self.iw - gap) / 2
        h = self.rh * 0.85
        self.toggle_btns = {}
        for i, (key, label, cmd) in enumerate((("live", "Live fill", a.toggle_live),
                                               ("grid", "Pixel grid", a.toggle_grid),
                                               ("snap", "Snap to grid", a.toggle_snap),
                                               ("aet3d", "3D AET table", a.toggle_aet3d))):
            r, c = divmod(i, 2)
            self.toggle_btns[key] = Button(t, page, label, x + c * (bw + gap), z - r * (h + gap), bw, h, cmd)
        z -= 2 * (h + gap) + L.gap

        z = section(page, t, "Scene file", x, z, self.iw)
        self.path_entry = Entry(t, page, x, z, self.iw, self.rh, "path/to/scene.json",
                                on_focus=a.on_typing, initial=a.cfg.default_save_path)
        z -= self.rh + L.gap * 0.5
        self._row_buttons(page, [("Save", lambda: a.save(self.path_entry.get())),
                                 ("Load", lambda: a.load(self.path_entry.get()))], z, self.rh * 0.85)
        z -= self.rh * 0.85 + L.gap * 1.5
        z = section(page, t, "Help", x, z, self.iw)
        Button(t, page, "Keyboard and mouse controls", x, z, self.iw, self.rh * 0.85, a.toggle_help)

    # ================================================================ sync
    def unfocus_entries(self) -> None:
        self.vertex_entry.unfocus()
        self.path_entry.unfocus()
        self.app.on_typing(False)

    def sync(self) -> None:
        a, t = self.app, self.t
        sc = a.scene
        drawing = a.interaction.mode == "draw"
        n_pts = len(a.interaction.draft)
        self.draw_btn.set_active(drawing)
        self.draw_btn.set_text(f"Drawing...  {n_pts} point{'s' if n_pts != 1 else ''} placed"
                               if drawing else "Draw on the board")
        self.close_btn.set_enabled(drawing and n_pts >= 3)
        self.undo_btn.set_enabled(drawing and n_pts > 0)
        self.cancel_btn.set_enabled(drawing)

        # scene list
        n = len(sc.polygons)
        rows = len(self.list_rows)
        pages = max(1, (n + rows - 1) // rows)
        self.list_page = min(self.list_page, pages - 1)
        if sc.selected is not None and sc.selected // rows != self.list_page:
            self.list_page = sc.selected // rows
        self.scene_count.setText(f"{n} polygon{'s' if n != 1 else ''}")
        for i, row in enumerate(self.list_rows):
            j = self.list_page * rows + i
            widgets = (row["btn"], row["vis"], row["del"])
            if j < n:
                sp = sc.polygons[j]
                for w in widgets:
                    w.show()
                row["swatch"].show()
                row["kind"].show()
                row["btn"].set_text(sp.name)
                row["btn"].set_active(j == sc.selected)
                row["swatch"]["frameColor"] = _rgb01(sp.color)
                row["kind"].setText(sp.kind())
                row["kind"].setFg(t["accent_text"] if j == sc.selected else t["text_dim"])
                row["vis"].set_text("hide" if sp.visible else "show")
            else:
                for w in widgets:
                    w.hide()
                row["swatch"].hide()
                row["kind"].hide()
        self.empty_hint.show() if n == 0 else self.empty_hint.hide()
        multi = pages > 1
        for w in (self.list_prev, self.list_next):
            w.show() if multi else w.hide()
        self.list_pager.setText(f"page {self.list_page + 1} / {pages}" if multi else "")

        # edit tab
        sp = sc.current
        if sp is None:
            self.sel_title.setText("No polygon selected")
            self.sel_sub.setText("Click a polygon on the board, or pick one in Shapes > Scene.")
            self.pos_text.setText("")
            self.rot_text.setText("-")
            self.scale_text.setText("-")
            self.swatch["frameColor"] = t["button"]
            for row in self.vertex_lines:
                for c in row:
                    c.setText("")
            self.vertex_more.setText("")
        else:
            info = sp.info(sc.width, sc.height, sc.r3d)
            self.sel_title.setText(sp.name)
            source = "" if sp.is_3d else f"  |  from {sp.source}"
            self.sel_sub.setText(f"{info['kind']}  |  {info['n_vertices']} vertices  |  "
                                 f"area {info['area']:.0f} px2{source}")
            self.pos_text.setText(f"x {sp.tx:+.2f}\ny {sp.ty:+.2f}")
            self.rot_text.setText(info["rotation"])
            self.scale_text.setText(f"{sp.sx:.2f}x")
            self.swatch["frameColor"] = _rgb01(sp.color)
            for s, v in zip(self.sliders, sp.color):
                s.set(v)
            v = info["vertices_px"]
            for i, row in enumerate(self.vertex_lines):
                for c in range(2):
                    k = i + c * len(self.vertex_lines)
                    row[c].setText(f"{k + 1:>2}  ({v[k][0]:6.1f}, {v[k][1]:6.1f})" if k < len(v) else "")
            extra = len(v) - 2 * len(self.vertex_lines)
            self.vertex_more.setText(f"+ {extra} more" if extra > 0 else "")

        # canvas tab
        self.res_seg.select(f"{a.fb.width} x {a.fb.height}")
        self.mode_seg.select(MODE_LABELS[a.mode])
        self.step_seg.select(STEP_LABELS[a.granularity])
        for key, on in (("live", a.live_fill), ("grid", a.show_grid), ("snap", a.snap),
                        ("aet3d", a.aet3d_enabled)):
            self.toggle_btns[key].set_active(on)
