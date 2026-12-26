"""Workbench: the large board where polygons live, are drawn by the user, and get filled.

The board surface IS the framebuffer: its texture is the engine's pixel array
(nearest-neighbour filtered, so every pixel is a visible square). Polygon
outlines, vertex handles, the user's in-progress drawing and the algorithm
visuals are drawn as thin layers just in front of the surface.

Board-local coordinates: x right, z up, board surface on the plane y = 0,
facing -Y. Canvas pixel (px, py) maps to x = (px/W - 0.5) * bw, z = (0.5 - py/H) * bh.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import NodePath, Point2, Point3, TextureStage, Vec3

from .geometry import make_box, make_lines, make_quad, make_text

# layer offsets in front of the surface (towards -Y)
LAYER = {"surface": 0.0, "grid": 0.004, "outline": 0.010, "draft": 0.014, "viz": 0.018, "handles": 0.024}


class Workbench:
    def __init__(self, render: NodePath, cfg, texture):
        self.cfg = cfg
        self.wb = cfg.lab.workbench
        self.texture = texture
        self.root = render.attachNewNode("workbench")
        self.root.setPos(*self.wb.position)
        self.board_width = float(self.wb.width)
        self.static: NodePath | None = None
        self.outlines = self.root.attachNewNode("outlines")
        self.draft = self.root.attachNewNode("draft")
        self.viz = self.root.attachNewNode("viz")
        self.W = self.H = 1
        self.board_height = self.board_width
        self.grid_visible = bool(cfg.canvas.show_grid)

    # ---------- construction ----------
    def build(self, width_px: int, height_px: int, uv_scale=(1.0, 1.0)) -> None:
        self.W, self.H = int(width_px), int(height_px)
        self.board_height = self.board_width * self.H / self.W
        if self.static is not None:
            self.static.removeNode()
        self.static = self.root.attachNewNode("static")
        bw, bh = self.board_width, self.board_height

        surface = make_quad("board_surface", bw, bh)
        surface.setTexture(self.texture)
        surface.setTexScale(TextureStage.getDefault(), *uv_scale)
        surface.setLightOff()
        surface.reparentTo(self.static)

        frame = self.wb.frame_color
        t = bw * 0.02
        for pos, size in (((0, 0.03, bh / 2 + t / 2), (bw + 2 * t, 0.06, t)),
                          ((0, 0.03, -bh / 2 - t / 2), (bw + 2 * t, 0.06, t)),
                          ((-bw / 2 - t / 2, 0.03, 0), (t, 0.06, bh)),
                          ((bw / 2 + t / 2, 0.03, 0), (t, 0.06, bh))):
            b = make_box("frame", *size, frame)
            b.reparentTo(self.static)
            b.setPos(*pos)
        back = make_box("backing", bw + 2 * t, 0.04, bh + 2 * t, frame)
        back.reparentTo(self.static)
        back.setPos(0, 0.08, 0)

        # stand down to the floor
        floor_z = -self.root.getZ()
        bottom = -bh / 2 - t
        leg_h = max(bottom - floor_z, 0.01)
        for x in (-bw * 0.35, bw * 0.35):
            leg = make_box("leg", t * 1.2, t * 1.2, leg_h, self.wb.stand_color)
            leg.reparentTo(self.static)
            leg.setPos(x, 0.08, floor_z + leg_h / 2)
        foot = make_box("foot", bw * 0.9, 0.8, 0.06, self.wb.stand_color)
        foot.reparentTo(self.static)
        foot.setPos(0, 0.08, floor_z + 0.03)

        cols = self.cfg.canvas
        rs = max(bw * 0.017, 0.07)
        make_text(self.static, self.wb.label, (0, -0.02, bh / 2 + t + rs * 2.2 + 0.12), 0.2,
                  self.cfg.colors.label)

        # rulers: pixel coordinates along the top (x) and left (y) edges
        step = _nice_step(max(self.W, self.H) / max(cols.ruler_labels, 1))
        for px in range(0, self.W + 1, step):
            p = self.to_local(px, 0, "grid")
            make_text(self.static, str(px), (p.x, -0.02, bh / 2 + t + rs * 0.5), rs, cols.ruler_color)
        for py in range(0, self.H + 1, step):
            p = self.to_local(0, py, "grid")
            make_text(self.static, str(py), (-bw / 2 - t - rs * 0.6, -0.02, p.z - rs * 0.3), rs,
                      cols.ruler_color, align="right")
        make_text(self.static, "x", (bw / 2 + t + rs, -0.02, bh / 2 + t + rs * 0.5), rs, cols.ruler_color)
        make_text(self.static, "y", (-bw / 2 - t - rs * 0.6, -0.02, -bh / 2 - t - rs * 1.4), rs,
                  cols.ruler_color, align="right")
        make_text(self.static, f"{self.W} x {self.H} framebuffer", (0, -0.02, -bh / 2 - t - 0.2),
                  0.12, self.cfg.colors.label)

        self.grid = None
        if self.W <= cols.grid_max_columns:
            lines = []
            for i in range(self.W + 1):
                x = (i / self.W - 0.5) * bw
                lines.append([(x, -LAYER["grid"], -bh / 2), (x, -LAYER["grid"], bh / 2)])
            for j in range(self.H + 1):
                z = (0.5 - j / self.H) * bh
                lines.append([(-bw / 2, -LAYER["grid"], z), (bw / 2, -LAYER["grid"], z)])
            self.grid = make_lines("pixel_grid", lines, cols.grid_color)
            self.grid.reparentTo(self.static)
            self.set_grid_visible(self.grid_visible)

    def set_grid_visible(self, visible: bool) -> None:
        self.grid_visible = visible
        if getattr(self, "grid", None) is not None:
            self.grid.show() if visible else self.grid.hide()

    # ---------- coordinate mapping ----------
    @property
    def pixel_size(self) -> float:
        return self.board_width / self.W

    def to_local(self, px: float, py: float, layer: str = "outline") -> Point3:
        return Point3((px / self.W - 0.5) * self.board_width, -LAYER[layer],
                      (0.5 - py / self.H) * self.board_height)

    def to_pixels(self, x: float, z: float) -> tuple[float, float]:
        return (x / self.board_width + 0.5) * self.W, (0.5 - z / self.board_height) * self.H

    def project_to_mouse(self, base, px: float, py: float) -> tuple[float, float] | None:
        """Canvas pixel -> mouse film coordinates (inverse of pick; used by tests)."""
        p_cam = base.cam.getRelativePoint(self.root, self.to_local(px, py, "surface"))
        film = Point2()
        if base.camLens.project(p_cam, film):
            return film.x, film.y
        return None

    def center_world(self) -> Point3:
        return self.root.getPos()

    def normal_world(self) -> Vec3:
        return self.root.getParent().getRelativeVector(self.root, Vec3(0, -1, 0))

    def pick(self, base, mouse) -> tuple[float, float, bool] | None:
        """Ray through `mouse` -> board plane. Returns (px, py, inside_canvas) or None.

        `mouse` is (x, y) in [-1, 1] film coordinates of the 3D viewport
        (LabApp.mouse_in_viewport() converts the window mouse position).
        """
        if mouse is None:
            return None
        near, far = Point3(), Point3()
        if not base.camLens.extrude(Point2(*mouse), near, far):
            return None
        n = self.root.getRelativePoint(base.cam, near)
        f = self.root.getRelativePoint(base.cam, far)
        if abs(f.y - n.y) < 1e-9:
            return None
        t = -n.y / (f.y - n.y)
        if t < 0:
            return None
        p = n + (f - n) * t
        px, py = self.to_pixels(p.x, p.z)
        return px, py, (0 <= px <= self.W and 0 <= py <= self.H)

    # ---------- dynamic layers ----------
    def _handle(self, parent, px, py, color, size) -> None:
        h = make_box("handle", size, size * 0.4, size, color)
        h.setLightOff()
        h.reparentTo(parent)
        h.setPos(self.to_local(px, py, "handles"))
        h.setR(45)

    def handle_size(self) -> float:
        return max(self.pixel_size * 0.9, self.board_width * 0.012)

    def draw_scene(self, scene, show_handles: bool = True) -> None:
        """Outlines of every polygon; 3D objects as a wireframe (hidden edges faint)."""
        self.outlines.getChildren().detach()
        cols = self.cfg.colors
        for i, sp in enumerate(scene.polygons):
            if not sp.visible:
                continue
            selected = i == scene.selected
            light = [min(255, c + (255 - c) * 0.55) for c in sp.color]
            parts = sp.outline(scene.width, scene.height, scene.r3d)
            for role, closed in (("back", False), ("front", True), ("front", False)):
                lines = [[self.to_local(x, y, "outline") for x, y in pts]
                         for pts, c, r in parts if r == role and c == closed]
                if not lines:
                    continue
                color = cols.hidden_edge if role == "back" else (cols.selected if selected else light)
                thick = 1.0 if role == "back" else (3.0 if selected else 1.5)
                make_lines(f"outline_{i}_{role}", lines, color, thickness=thick,
                           closed=closed).reparentTo(self.outlines)
            if selected:
                pts = np.vstack([p for p, _, _ in parts])
                if show_handles and not sp.is_3d:
                    for x, y in pts:
                        self._handle(self.outlines, x, y, cols.vertex, self.handle_size())
                top = pts[int(pts[:, 1].argmin())]
                p = self.to_local(top[0], top[1], "handles")
                make_text(self.outlines, sp.name, (p.x, p.y, p.z + self.handle_size() * 1.6),
                          0.13, cols.selected)

    def draw_draft(self, points: list[tuple[float, float]], hover: tuple[float, float] | None) -> None:
        self.draft.getChildren().detach()
        if not points and hover is None:
            return
        cols = self.cfg.colors
        loc = [self.to_local(x, y, "draft") for x, y in points]
        if len(loc) >= 2:
            make_lines("draft", [loc], cols.draft, thickness=2.5).reparentTo(self.draft)
        if hover is not None and loc:
            hv = self.to_local(*hover, "draft")
            preview = [[loc[-1], hv]]
            if len(loc) >= 2:
                preview.append([hv, loc[0]])
            make_lines("draft_hover", preview, cols.draft_hover, thickness=1.5).reparentTo(self.draft)
        for i, (x, y) in enumerate(points):
            self._handle(self.draft, x, y, cols.draft if i else cols.vertex, self.handle_size())
        if hover is not None:
            self._handle(self.draft, *hover, cols.draft_hover, self.handle_size() * 0.7)

    def clear_viz(self) -> None:
        self.viz.getChildren().detach()



def _nice_step(raw: float) -> int:
    """Round a tick spacing up to 1, 2, 4, 5 x 10^k (in pixels)."""
    raw = max(raw, 1.0)
    mag = 1
    while mag * 10 <= raw:
        mag *= 10
    for m in (1, 2, 4, 5, 10):
        if m * mag >= raw:
            return int(m * mag)
    return int(10 * mag)
