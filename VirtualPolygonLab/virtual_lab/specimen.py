"""Specimen: the selected 3D object shown as a real, lit Panda3D model on a pedestal.

It is turned exactly like the object on the board (same yaw / pitch / roll), so
you can walk around the actual solid while the board shows what YOUR rasterizer
makes of its projection.
"""
from __future__ import annotations

import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          GeomVertexWriter, NodePath)

from graphics_engine.mesh3d import newell_normal, rotation_matrix

from .geometry import make_box, make_lines, make_text


def triangulate(pts3: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of one planar face (convex or concave)."""
    n = len(pts3)
    if n == 3:
        return [(0, 1, 2)]
    normal = newell_normal(pts3)
    drop = int(np.argmax(np.abs(normal)))                       # project onto the best 2D plane
    keep = [i for i in range(3) if i != drop]
    p = pts3[:, keep]
    sign = 1.0 if normal[drop] >= 0 else -1.0
    if drop == 1:
        sign = -sign                                            # (x, z) plane flips orientation

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    idx = list(range(n))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if sign * cross(p[i0], p[i1], p[i2]) <= 1e-12:
                continue                                        # reflex corner, not an ear
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                c1, c2, c3 = (sign * cross(p[i0], p[i1], p[j]), sign * cross(p[i1], p[i2], p[j]),
                              sign * cross(p[i2], p[i0], p[j]))
                if c1 >= 0 and c2 >= 0 and c3 >= 0:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:                                          # degenerate input: fall back to a fan
        tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
    return tris


class Specimen:
    def __init__(self, render: NodePath, cfg):
        self.cfg = cfg.lab.specimen
        self.colors = cfg.colors
        self.enabled = bool(self.cfg.enabled)
        self.root = render.attachNewNode("specimen")
        self.root.setPos(*self.cfg.position)
        self.obj = self.root.attachNewNode("object")
        self._key = None
        if not self.enabled:
            self.root.hide()
            return
        h = self.cfg.pedestal_height
        ped = make_box("pedestal", 0.9, 0.9, h, self.cfg.pedestal_color)
        ped.reparentTo(self.root)
        ped.setPos(0, 0, h / 2)
        top = make_box("pedestal_top", 1.05, 1.05, 0.06, [c * 1.25 for c in self.cfg.pedestal_color])
        top.reparentTo(self.root)
        top.setPos(0, 0, h + 0.03)
        make_text(self.root, self.cfg.label, (0, -0.47, h * 0.62), 0.12, self.colors.label)
        self.caption = make_text(self.root, "", (0, -0.47, h * 0.45), 0.08, self.colors.label)
        self.obj.setPos(0, 0, h + 0.1 + self.cfg.size)

    def show(self, sp) -> None:
        """Build the model for a SceneMesh (or clear it for None)."""
        if not self.enabled:
            return
        key = None if sp is None else (id(sp.mesh), sp.rotation, sp.pitch, sp.roll, sp.color, sp.sx)
        if key == self._key:
            return
        self._key = key
        self.obj.getChildren().detach()
        if sp is None:
            self.caption.node().setText("select a 3D object")
            return
        self.caption.node().setText(f"{sp.name}: {len(sp.mesh.vertices)} vertices, {len(sp.mesh.faces)} faces")
        size = self.cfg.size * min(sp.sx, 1.4)
        v = (sp.mesh.vertices @ rotation_matrix(sp.rotation, sp.pitch, sp.roll).T) * size
        # model axes (x right, y up, z away)  ->  Panda (x right, y away, z up)
        pv = np.c_[v[:, 0], v[:, 2], v[:, 1]]

        vd = GeomVertexData("specimen", GeomVertexFormat.getV3n3(), Geom.UHStatic)
        vw, nw = GeomVertexWriter(vd, "vertex"), GeomVertexWriter(vd, "normal")
        tris = GeomTriangles(Geom.UHStatic)
        base = 0
        for face in sp.mesh.faces:
            pts = v[face]
            n = newell_normal(pts)
            n = n / (np.linalg.norm(n) or 1.0)
            for i in face:
                vw.addData3(*pv[i])
                nw.addData3(n[0], n[2], n[1])
            for a, b, c in triangulate(pts):
                tris.addVertices(base + a, base + c, base + b)          # axis swap mirrors winding
            base += len(face)
        geom = Geom(vd)
        geom.addPrimitive(tris)
        node = GeomNode("specimen_mesh")
        node.addGeom(geom)
        model = self.obj.attachNewNode(node)
        model.setColor(*(c / 255 for c in sp.color), 1)
        model.setTwoSided(True)
        edges = [[tuple(pv[a] * 1.004), tuple(pv[b] * 1.004)] for a, b in sp.mesh.edges]
        make_lines("specimen_edges", edges, self.cfg.edge_color, thickness=1.5).reparentTo(self.obj)
