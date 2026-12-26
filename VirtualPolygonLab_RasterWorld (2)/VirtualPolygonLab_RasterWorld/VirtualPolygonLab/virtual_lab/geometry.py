"""Procedural Panda3D geometry (no model files needed): quads, boxes, lines, text."""
from __future__ import annotations

from typing import Iterable, Sequence

from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                          GeomVertexWriter, LineSegs, NodePath, TextNode, TransparencyAttrib)


def _vdata(name: str, with_uv: bool):
    fmt = GeomVertexFormat.getV3n3t2() if with_uv else GeomVertexFormat.getV3n3()
    vd = GeomVertexData(name, fmt, Geom.UHStatic)
    return vd, GeomVertexWriter(vd, "vertex"), GeomVertexWriter(vd, "normal"), \
        (GeomVertexWriter(vd, "texcoord") if with_uv else None)


def make_quad(name: str, width: float, height: float, color=None, uv: bool = True,
              origin: str = "center") -> NodePath:
    """Flat rectangle in the XZ plane facing -Y (towards a viewer standing at -Y)."""
    x0, z0 = (-width / 2, -height / 2) if origin == "center" else (0.0, 0.0)
    vd, v, n, t = _vdata(name, uv)
    for (x, z, u, w) in ((x0, z0, 0, 0), (x0 + width, z0, 1, 0),
                         (x0 + width, z0 + height, 1, 1), (x0, z0 + height, 0, 1)):
        v.addData3(x, 0, z)
        n.addData3(0, -1, 0)
        if t:
            t.addData2(u, w)
    tris = GeomTriangles(Geom.UHStatic)
    tris.addVertices(0, 1, 2)
    tris.addVertices(0, 2, 3)
    geom = Geom(vd)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_ = NodePath(node)
    if color is not None:
        set_color(np_, color)
    return np_


def make_floor(name: str, width: float, depth: float, color) -> NodePath:
    """Horizontal quad (XY plane) facing +Z."""
    vd, v, n, _ = _vdata(name, False)
    for x, y in ((-width / 2, -depth / 2), (width / 2, -depth / 2),
                 (width / 2, depth / 2), (-width / 2, depth / 2)):
        v.addData3(x, y, 0)
        n.addData3(0, 0, 1)
    tris = GeomTriangles(Geom.UHStatic)
    tris.addVertices(0, 1, 2)
    tris.addVertices(0, 2, 3)
    geom = Geom(vd)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_ = NodePath(node)
    set_color(np_, color)
    return np_


def make_box(name: str, sx: float, sy: float, sz: float, color=None) -> NodePath:
    """Axis-aligned box centred on the origin, with normals for lighting."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
             ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
             ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
             ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
             ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
             ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)])]
    vd, v, n, _ = _vdata(name, False)
    tris = GeomTriangles(Geom.UHStatic)
    for i, (normal, corners) in enumerate(faces):
        for c in corners:
            v.addData3(*c)
            n.addData3(*normal)
        b = i * 4
        tris.addVertices(b, b + 1, b + 2)
        tris.addVertices(b, b + 2, b + 3)
    geom = Geom(vd)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_ = NodePath(node)
    if color is not None:
        set_color(np_, color)
    return np_


def make_lines(name: str, polylines: Iterable[Sequence[tuple[float, float, float]]], color,
               thickness: float = 1.0, closed: bool = False) -> NodePath:
    ls = LineSegs(name)
    ls.setThickness(thickness)
    ls.setColor(*_rgba(color))
    for pts in polylines:
        pts = list(pts)
        if len(pts) < 2:
            continue
        ls.moveTo(*pts[0])
        for p in pts[1:]:
            ls.drawTo(*p)
        if closed:
            ls.drawTo(*pts[0])
    np_ = NodePath(ls.create())
    np_.setLightOff()
    if _rgba(color)[3] < 1:
        np_.setTransparency(TransparencyAttrib.MAlpha)
    return np_


def make_text(parent: NodePath, text: str, pos, scale: float, color, align: str = "center",
              card=None, name: str = "text") -> NodePath:
    tn = TextNode(name)
    tn.setText(text)
    tn.setAlign({"left": TextNode.ALeft, "right": TextNode.ARight}.get(align, TextNode.ACenter))
    tn.setTextColor(*_rgba(color))
    if card is not None:
        tn.setCardColor(*_rgba(card))
        tn.setCardAsMargin(0.3, 0.3, 0.15, 0.15)
        tn.setCardDecal(True)
    np_ = parent.attachNewNode(tn)
    np_.setPos(*pos)
    np_.setScale(scale)
    np_.setLightOff()
    np_.setTransparency(TransparencyAttrib.MAlpha)
    return np_


def _rgba(color) -> tuple[float, float, float, float]:
    c = list(color)
    if len(c) == 3:
        c.append(1.0)
    if any(x > 1.0 for x in c[:3]):  # 0-255 colours
        c = [x / 255.0 for x in c[:3]] + [c[3] if c[3] <= 1.0 else c[3] / 255.0]
    return tuple(float(x) for x in c)


def set_color(np_: NodePath, color) -> None:
    rgba = _rgba(color)
    np_.setColor(*rgba)
    if rgba[3] < 1:
        np_.setTransparency(TransparencyAttrib.MAlpha)


rgba = _rgba
