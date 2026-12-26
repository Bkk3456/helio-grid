"""Virtual Screen module: a wall display that shows the engine's framebuffer.

It shares the same Panda3D Texture as the workbench, so whatever the
rasterizer writes appears here too - this is the real output of the engine,
not a 3D re-render of the polygons.
"""
from __future__ import annotations

from panda3d.core import NodePath, Point3, TextureStage, Vec3

from .geometry import make_box, make_quad, make_text


class VirtualScreen:
    def __init__(self, render: NodePath, cfg, texture):
        self.cfg = cfg
        self.sc = cfg.lab.screen
        self.texture = texture
        self.root = render.attachNewNode("virtual_screen")
        self.root.setPos(*self.sc.position)
        self.root.setH(self.sc.heading)
        self.static: NodePath | None = None

    def build(self, width_px: int, height_px: int, uv_scale=(1.0, 1.0)) -> None:
        if self.static is not None:
            self.static.removeNode()
        self.static = self.root.attachNewNode("static")
        w = float(self.sc.width)
        h = w * height_px / width_px
        bezel = w * 0.03

        surface = make_quad("screen_surface", w, h)
        self.surface = surface
        surface.setTexture(self.texture)
        surface.setTexScale(TextureStage.getDefault(), *uv_scale)
        surface.setLightOff()
        surface.reparentTo(self.static)

        body = make_box("screen_body", w + 2 * bezel, 0.12, h + 2 * bezel, self.sc.frame_color)
        body.reparentTo(self.static)
        body.setPos(0, 0.07, 0)

        floor_z = -self.root.getZ()
        pole_h = max(-h / 2 - bezel - floor_z, 0.01)
        pole = make_box("pole", 0.12, 0.12, pole_h, self.sc.frame_color)
        pole.reparentTo(self.static)
        pole.setPos(0, 0.1, floor_z + pole_h / 2)
        base_ = make_box("screen_base", w * 0.4, 0.7, 0.06, self.sc.frame_color)
        base_.reparentTo(self.static)
        base_.setPos(0, 0.1, floor_z + 0.03)

        self.label = make_text(self.static, self.sc.label, (0, -0.02, h / 2 + bezel + 0.2), 0.24,
                               self.cfg.colors.label)

    def show_texture(self, texture, depth: bool) -> None:
        """Switch between the colour framebuffer and the Z-buffer view."""
        self.surface.setTexture(texture, 1)
        self.label.node().setText(self.sc.depth_label if depth else self.sc.label)

    def center_world(self) -> Point3:
        return self.root.getPos()

    def normal_world(self) -> Vec3:
        return self.root.getParent().getRelativeVector(self.root, Vec3(0, -1, 0))
