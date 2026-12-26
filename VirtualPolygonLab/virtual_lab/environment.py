"""Environment module: the 3D laboratory room, built from settings.json."""
from __future__ import annotations

from panda3d.core import AmbientLight, DirectionalLight, Material, NodePath, PointLight

from .geometry import make_box, make_floor, make_lines, make_quad


class LabEnvironment:
    def __init__(self, render: NodePath, cfg):
        self.cfg = cfg
        room = cfg.lab.room
        self.width, self.depth, self.height = room.width, room.depth, room.height
        self.root = render.attachNewNode("environment")
        self._build_room(room)
        self._build_lights(render, room)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) walkable area."""
        return -self.width / 2, self.width / 2, -self.depth / 2, self.depth / 2

    def _build_room(self, room) -> None:
        w, d, h = self.width, self.depth, self.height
        make_floor("floor", w, d, room.floor_color).reparentTo(self.root)

        # floor grid: a reminder that the lab is itself a coordinate space
        s = room.floor_grid_spacing
        lines = []
        n_x, n_y = int(w / s), int(d / s)
        for i in range(n_x + 1):
            x = -w / 2 + i * s
            lines.append([(x, -d / 2, 0.005), (x, d / 2, 0.005)])
        for j in range(n_y + 1):
            y = -d / 2 + j * s
            lines.append([(-w / 2, y, 0.005), (w / 2, y, 0.005)])
        make_lines("floor_grid", lines, room.floor_grid_color).reparentTo(self.root)

        ceiling = make_floor("ceiling", w, d, room.ceiling_color)
        ceiling.reparentTo(self.root)
        ceiling.setPos(0, 0, h)
        ceiling.setP(180)

        # walls: quads face -Y by default, so rotate each to face the room centre
        for name, pos, heading, width in (("wall_n", (0, d / 2, h / 2), 0, w),
                                          ("wall_s", (0, -d / 2, h / 2), 180, w),
                                          ("wall_e", (w / 2, 0, h / 2), -90, d),
                                          ("wall_w", (-w / 2, 0, h / 2), 90, d)):
            wall = make_quad(name, width, h, room.wall_color, uv=False)
            wall.reparentTo(self.root)
            wall.setPos(*pos)
            wall.setH(heading)

        # skirting strip for depth cues
        trim = [c * room.trim_shade for c in room.wall_color]
        for pos, size in (((0, d / 2 - 0.05, 0.1), (w, 0.1, 0.2)),
                          ((0, -d / 2 + 0.05, 0.1), (w, 0.1, 0.2)),
                          ((w / 2 - 0.05, 0, 0.1), (0.1, d, 0.2)),
                          ((-w / 2 + 0.05, 0, 0.1), (0.1, d, 0.2))):
            b = make_box("trim", *size, trim)
            b.reparentTo(self.root)
            b.setPos(*pos)

    def _build_lights(self, render: NodePath, room) -> None:
        # A white material makes every renderer (GPU or software) light the node
        # colours consistently; each object's own colour still tints it.
        mat = Material("lab_material")
        mat.setAmbient((1, 1, 1, 1))
        mat.setDiffuse((1, 1, 1, 1))
        render.setMaterial(mat)

        amb = AmbientLight("ambient")
        amb.setColor((*room.ambient_light, 1))
        render.setLight(render.attachNewNode(amb))

        sun = DirectionalLight("sun")
        sun.setColor((*room.sun_light, 1))
        sun_np = render.attachNewNode(sun)
        sun_np.setHpr(*room.sun_hpr)
        render.setLight(sun_np)

        lamp = PointLight("ceiling_lamp")
        lamp.setColor((*room.lamp_color, 1))
        lamp.setAttenuation(tuple(room.lamp_attenuation))
        lamp_np = render.attachNewNode(lamp)
        lamp_np.setPos(0, 0, self.height - 0.3)
        render.setLight(lamp_np)
