"""Camera module: first-person navigation.

WASD move, Q/E down/up, Shift faster, hold the right mouse button to look
around (keys come from settings.json). Movement is paused while the user is
typing into a text box.
"""
from __future__ import annotations

import math

from panda3d.core import Point3, Vec3


class FirstPersonCamera:
    def __init__(self, base, cfg, bounds: tuple[float, float, float, float]):
        self.base = base
        self.cfg = cfg.camera
        self.keys_cfg = cfg.keys
        self.bounds = bounds
        self.enabled = True
        self.pressed: dict[str, bool] = {}
        self.looking = False
        self._last_mouse = None

        base.disableMouse()
        base.camLens.setNear(0.05)
        base.camera.setPos(*self.cfg.start)
        base.camera.lookAt(Point3(*self.cfg.look_at))

        for action in ("forward", "back", "left", "right", "up", "down", "fast"):
            key = self.keys_cfg[action]
            base.accept(key, self._set, [action, True])
            base.accept(f"{key}-up", self._set, [action, False])
            if key != "shift":
                base.accept(f"shift-{key}", self._set, [action, True])
        look = self.keys_cfg.look
        base.accept(look, self._start_look)
        base.accept(f"{look}-up", self._stop_look)
        base.accept(f"shift-{look}", self._start_look)

    def _set(self, action: str, value: bool) -> None:
        self.pressed[action] = value

    def _start_look(self) -> None:
        self.looking = True
        self._last_mouse = None

    def _stop_look(self) -> None:
        self.looking = False

    def release_all(self) -> None:
        self.pressed.clear()
        self.looking = False

    # ---------- per-frame ----------
    def update(self, dt: float) -> None:
        cam = self.base.camera
        mw = self.base.mouseWatcherNode
        if self.looking and mw is not None and mw.hasMouse():
            m = mw.getMouse()
            if self._last_mouse is not None:
                dx, dy = m.x - self._last_mouse[0], m.y - self._last_mouse[1]
                sens = self.cfg.mouse_sensitivity * 360
                cam.setH(cam.getH() - dx * sens)
                cam.setP(max(-85.0, min(85.0, cam.getP() + dy * sens)))
            self._last_mouse = (m.x, m.y)

        if not self.enabled:
            return
        move = Vec3(0, 0, 0)
        p = self.pressed
        heading = math.radians(cam.getH())
        fwd = Vec3(-math.sin(heading), math.cos(heading), 0)
        right = Vec3(math.cos(heading), math.sin(heading), 0)
        if p.get("forward"):
            move += fwd
        if p.get("back"):
            move -= fwd
        if p.get("right"):
            move += right
        if p.get("left"):
            move -= right
        if p.get("up"):
            move.z += 1
        if p.get("down"):
            move.z -= 1
        if move.length() == 0:
            return
        move.normalize()
        speed = self.cfg.move_speed * (self.cfg.fast_multiplier if p.get("fast") else 1.0)
        pos = cam.getPos() + move * speed * dt
        self.set_position(pos)

    def set_position(self, pos) -> None:
        xmin, xmax, ymin, ymax = self.bounds
        m = self.cfg.wall_margin
        x = min(max(pos.x, xmin + m), xmax - m)
        y = min(max(pos.y, ymin + m), ymax - m)
        z = min(max(pos.z, self.cfg.min_height), self.cfg.max_height)
        self.base.camera.setPos(x, y, z)

    def focus(self, target: Point3, normal: Vec3, distance: float) -> None:
        """Stand `distance` in front of a surface (normal points towards the viewer)."""
        n = Vec3(normal)
        n.normalize()
        self.set_position(Point3(target) + n * distance)
        self.base.camera.lookAt(target)
