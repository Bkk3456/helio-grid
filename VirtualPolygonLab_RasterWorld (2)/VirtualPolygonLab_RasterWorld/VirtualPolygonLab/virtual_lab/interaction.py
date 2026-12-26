"""Interaction module: mouse on the workbench + keyboard shortcuts.

Select mode (default)
  click a polygon            select it (brings it to the front)
  drag inside selected       move it
  drag a vertex handle       reshape it (works for any polygon, preset or custom)
  click empty canvas         deselect
  shift-drag a 3D object     rotate it in 3D (left/right = yaw, up/down = pitch)
Draw mode ("Draw" button)
  click                      add a vertex where the mouse ray hits the board
  Enter / "Close"            finish the polygon (>= 3 points)
  Backspace / "Undo pt"      remove the last point
  Esc / "Cancel"             abandon the drawing
"""
from __future__ import annotations

import math


class Interaction:
    def __init__(self, app):
        self.app = app
        self.base = app
        self.mode = "select"
        self.draft: list[tuple[float, float]] = []
        self.drag = None
        self._last_hover = None
        app.accept("mouse1", self.on_press)
        app.accept("mouse1-up", self.on_release)
        app.accept("shift-mouse1", self.on_press)
        app.accept("shift-mouse1-up", self.on_release)
        self._bind_keys()

    # ---------------- keyboard ----------------
    def _bind_keys(self) -> None:
        a, k = self.app, self.app.cfg.keys
        st = self.app.cfg.transform_steps
        actions = {
            "focus_board": a.focus_board, "focus_screen": a.focus_screen,
            "play_pause": a.toggle_play, "step": a.step_once, "finish": a.finish,
            "rasterize_all": lambda: a.rasterize(False),
            "close_shape": a.close_draft, "cancel": a.cancel_draft, "undo_point": a.undo_point,
            "delete": a.delete_selected, "next_polygon": a.select_next,
            "move_left": lambda: a.move(-st.move, 0), "move_right": lambda: a.move(st.move, 0),
            "move_up": lambda: a.move(0, -st.move), "move_down": lambda: a.move(0, st.move),
            "rotate_ccw": lambda: a.rotate(-st.rotate), "rotate_cw": lambda: a.rotate(st.rotate),
            "scale_down": lambda: a.scale(1 / st.scale), "scale_up": lambda: a.scale(st.scale),
            "toggle_snap": a.toggle_snap, "toggle_help": a.toggle_help, "toggle_ui": a.toggle_ui,
            "view_overview": a.focus_overview, "toggle_granularity": a.toggle_granularity,
            "tilt_up": lambda: a.tilt(-a.cfg.render3d.tilt_step),
            "tilt_down": lambda: a.tilt(a.cfg.render3d.tilt_step),
            "toggle_depth_view": a.toggle_depth_view,
        }
        repeatable = {"move_left", "move_right", "move_up", "move_down",
                      "rotate_ccw", "rotate_cw", "scale_down", "scale_up", "step", "tilt_up", "tilt_down"}
        for name, fn in actions.items():
            key = k[name]
            guarded = self._unless_typing(fn)
            self.app.accept(key, guarded)
            if name in repeatable:
                self.app.accept(f"{key}-repeat", guarded)

    def _unless_typing(self, fn):
        def wrapped(*_):
            if not self.app.typing:
                fn()
        return wrapped

    # ---------------- helpers ----------------
    def _over_gui(self) -> bool:
        mw = self.base.mouseWatcherNode
        return mw is not None and mw.hasMouse() and mw.isOverRegion()

    def _shift_down(self) -> bool:
        from panda3d.core import KeyboardButton
        mw = self.base.mouseWatcherNode
        return mw is not None and mw.isButtonDown(KeyboardButton.shift())

    def _snap(self, px: float, py: float) -> tuple[float, float]:
        if self.app.snap:
            return float(round(px)), float(round(py))
        return px, py

    def _clamp(self, px: float, py: float) -> tuple[float, float]:
        sc = self.app.scene
        return min(max(px, 0.0), float(sc.width)), min(max(py, 0.0), float(sc.height))

    # ---------------- draw mode ----------------
    def start_draw(self) -> None:
        self.mode = "draw"
        self.draft = []
        self.drag = None

    def stop_draw(self) -> None:
        self.mode = "select"
        self.draft = []
        self._last_hover = None
        self.app.workbench.draw_draft([], None)

    # ---------------- mouse ----------------
    def on_press(self) -> None:
        if self._over_gui():
            return
        if self.app.typing:  # clicking the 3D view leaves the text box
            self.app.sidebar.unfocus_entries()
        hit = self.app.workbench.pick(self.base, self.app.mouse_in_viewport())
        if hit is None:
            return
        px, py, inside = hit
        if not inside:
            return
        sc = self.app.scene
        if self.mode == "draw":
            p = self._snap(px, py)
            if self.draft and math.dist(p, self.draft[-1]) < 1e-6:
                return
            if len(self.draft) >= 3 and math.dist(p, self.draft[0]) <= self._pick_radius():
                self.app.close_draft()  # clicking the first point closes the shape
                return
            self.draft.append(p)
            self.app.on_draft_changed()
            return

        if self._shift_down():
            idx = sc.hit_test(px, py)
            if idx is not None and sc.polygons[idx].is_3d:
                if idx != sc.selected:
                    sc.move_to_top(idx)
                    self.app.on_selection_changed()
                sp = sc.current
                self.drag = ("orbit", px, py, sp.rotation, sp.pitch)
                self.app.begin_edit()
                return

        v = sc.nearest_vertex(px, py, self._pick_radius())
        if v is not None:
            self.drag = ("vertex", v)
            self.app.begin_edit()
            return
        idx = sc.hit_test(px, py)
        if idx is None:
            sc.select(None)
            self.app.on_selection_changed()
            return
        if idx != sc.selected:
            sc.move_to_top(idx)
            self.app.on_selection_changed()
        sp = sc.current
        self.drag = ("move", px, py, sp.tx, sp.ty)
        self.app.begin_edit()

    def on_release(self) -> None:
        if self.drag is not None:
            kind = self.drag[0]
            self.drag = None
            if kind == "vertex":
                self.app.scene.revalidate_current()
            self.app.on_scene_changed()

    def _pick_radius(self) -> float:
        return self.app.cfg.interaction.vertex_pick_radius * self.app.scene.width

    def update(self) -> None:
        if self.drag is None and self.mode != "draw":
            return
        hit = self.app.workbench.pick(self.base, self.app.mouse_in_viewport())
        if hit is None:
            return
        px, py, inside = hit
        sc = self.app.scene
        if self.drag is not None:
            if self.drag[0] == "vertex":
                x, y = self._clamp(*self._snap(px, py))
                sc.move_vertex(self.drag[1], x, y)
            elif self.drag[0] == "orbit":
                _, x0, y0, yaw0, pitch0 = self.drag
                k = self.app.cfg.render3d.orbit_degrees_per_canvas_width / sc.width
                sp = sc.current
                if sp is not None:
                    sp.rotation = (yaw0 - (px - x0) * k) % 360
                    sp.pitch = max(-89.0, min(89.0, pitch0 - (py - y0) * k))
            else:
                _, x0, y0, tx0, ty0 = self.drag
                sp = sc.current
                if sp is not None:
                    sp.tx = tx0 + (px - x0) / sc.width
                    sp.ty = ty0 + (py - y0) / sc.height
            self.app.on_scene_changed(live=True)
        elif self.mode == "draw":
            hover = self._snap(*self._clamp(px, py)) if inside else None
            if hover != self._last_hover:
                self._last_hover = hover
                self.app.workbench.draw_draft(self.draft, hover)
