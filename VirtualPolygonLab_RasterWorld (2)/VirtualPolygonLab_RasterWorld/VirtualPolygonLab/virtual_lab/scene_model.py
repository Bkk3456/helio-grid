"""Scene model: the list of polygons in the lab, independent of any 3D code.

Each ScenePolygon keeps its BASE shape in normalized canvas coordinates plus a
transform (translate / rotate / scale). Pixel coordinates are produced on demand
for whatever resolution the canvas currently has, so changing the resolution
never distorts or loses user shapes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from graphics_engine import Polygon
from graphics_engine import transformations as T
from graphics_engine.mesh3d import (Mesh, MeshError, Render3DSettings, faces_to_polygons, is_3d_spec,
                                    load_obj, mesh_from_spec, project_mesh, validate_mesh)
from graphics_engine.polygon_io import (PolygonError, classify, point_in_polygon,
                                        polygon_from_spec, validate_vertices)

SCENE_VERSION = 1


@dataclass
class ScenePolygon:
    name: str
    vertices: np.ndarray                  # (N, 2) normalized base shape
    color: tuple[int, int, int]
    tx: float = 0.0                       # translation, normalized canvas units
    ty: float = 0.0
    rotation: float = 0.0                 # degrees, about the shape centroid
    sx: float = 1.0
    sy: float = 1.0
    visible: bool = True
    source: str = "custom"                # preset name, "drawn", "typed", "file"
    warnings: list[str] = field(default_factory=list)

    # ---------- geometry in pixel space ----------
    def _base_pixels(self, w: int, h: int) -> np.ndarray:
        return self.vertices * np.array([w, h], dtype=np.float64)

    def matrix(self, w: int, h: int) -> np.ndarray:
        base = self._base_pixels(w, h)
        c = tuple(Polygon(base).centroid())
        return T.compose(T.scaling(self.sx, self.sy, c),
                         T.rotation(self.rotation, c),
                         T.translation(self.tx * w, self.ty * h))

    def pixel_vertices(self, w: int, h: int) -> np.ndarray:
        return T.apply(self.matrix(w, h), self._base_pixels(w, h))

    def to_polygon(self, w: int, h: int) -> Polygon:
        return Polygon(self.pixel_vertices(w, h), self.color, self.name)

    def has_transform(self) -> bool:
        return (self.tx, self.ty, self.rotation, self.sx, self.sy) != (0.0, 0.0, 0.0, 1.0, 1.0)

    def bake(self, w: int, h: int) -> None:
        """Fold the transform into the base vertices (used before vertex editing)."""
        if self.has_transform():
            self.vertices = self.pixel_vertices(w, h) / np.array([w, h], dtype=np.float64)
            self.reset_transform()

    def reset_transform(self) -> None:
        self.tx = self.ty = self.rotation = 0.0
        self.sx = self.sy = 1.0

    def kind(self) -> str:
        return classify(self.vertices)

    # ---------- generic interface shared with SceneMesh ----------
    is_3d = False

    def to_polygons(self, w: int, h: int, r3d=None, order: str = "") -> list[Polygon]:
        return [self.to_polygon(w, h)]

    def contains(self, px: float, py: float, w: int, h: int, r3d=None) -> bool:
        return point_in_polygon(px, py, self.pixel_vertices(w, h))

    def outline(self, w: int, h: int, r3d=None) -> list[tuple[np.ndarray, bool, str]]:
        """[(points, closed, role)] for drawing on the board."""
        return [(self.pixel_vertices(w, h), True, "front")]

    def info(self, w: int, h: int, r3d=None) -> dict:
        poly = self.to_polygon(w, h)
        return {"kind": self.kind(), "n_vertices": len(self.vertices), "area": poly.area(),
                "vertices_px": poly.vertices, "rotation": f"{self.rotation:.0f} deg"}

    # ---------- serialization ----------
    def to_dict(self) -> dict:
        return {"name": self.name, "color": list(self.color), "source": self.source,
                "visible": self.visible, "units": "normalized",
                "vertices": [[round(float(x), 6), round(float(y), 6)] for x, y in self.vertices],
                "transform": {"tx": self.tx, "ty": self.ty, "rotation": self.rotation,
                              "sx": self.sx, "sy": self.sy}}

    @classmethod
    def from_dict(cls, d: dict, file_resolution: tuple[int, int] | None = None) -> "ScenePolygon":
        verts = np.asarray(d["vertices"], dtype=np.float64)
        if d.get("units", "normalized") == "pixels":
            rw, rh = d.get("reference", file_resolution or (1, 1))
            verts = verts / np.array([rw, rh], dtype=np.float64)
        verts, warnings = validate_vertices(verts)
        t = d.get("transform", {})
        color = tuple(int(c) for c in d.get("color", (255, 255, 255)))
        return cls(d.get("name", "polygon"), verts, color, float(t.get("tx", 0)),
                   float(t.get("ty", 0)), float(t.get("rotation", 0)), float(t.get("sx", 1)),
                   float(t.get("sy", 1)), bool(d.get("visible", True)), d.get("source", "file"),
                   warnings)


@dataclass
class SceneMesh:
    """A 3D object: a mesh plus where it sits on the canvas and how it is turned.

    Rendering: project_mesh() culls, shades and projects it; every visible
    face becomes a DepthPolygon filled by the scan-line rasterizer with a Z-buffer.
    tx / ty / sx / sy / rotation behave like a 2D polygon's (rotation = yaw),
    plus pitch and roll for the extra dimension.
    """
    name: str
    mesh: Mesh
    color: tuple[int, int, int]
    center: tuple[float, float] = (0.5, 0.5)     # normalized canvas position
    radius: float = 0.38                         # fraction of the shorter canvas side
    tx: float = 0.0
    ty: float = 0.0
    rotation: float = 0.0                        # yaw, degrees
    pitch: float = 0.0
    roll: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    visible: bool = True
    source: str = "3d"
    warnings: list[str] = field(default_factory=list)
    double_sided: bool = False
    home: tuple[float, float, float] = (0.0, 0.0, 0.0)
    is_3d = True

    @property
    def vertices(self) -> np.ndarray:
        return self.mesh.vertices

    def project(self, w: int, h: int, r3d: Render3DSettings | None = None):
        r3d = r3d or Render3DSettings()
        cx, cy = (self.center[0] + self.tx) * w, (self.center[1] + self.ty) * h
        return project_mesh(self.mesh, self.rotation, self.pitch, self.roll, self.sx, (cx, cy),
                            self.radius * min(w, h), self.color, r3d, self.double_sided)

    def to_polygons(self, w: int, h: int, r3d=None, order: str = "front_to_back") -> list[Polygon]:
        return faces_to_polygons(self.project(w, h, r3d), self.name, order or "front_to_back")

    def pixel_vertices(self, w: int, h: int, r3d=None) -> np.ndarray:
        return self.project(w, h, r3d).screen

    def contains(self, px: float, py: float, w: int, h: int, r3d=None) -> bool:
        return any(point_in_polygon(px, py, f.points) for f in self.project(w, h, r3d).visible_faces)

    def outline(self, w: int, h: int, r3d=None) -> list[tuple[np.ndarray, bool, str]]:
        proj = self.project(w, h, r3d)
        front = set()
        for f in proj.visible_faces:
            face = self.mesh.faces[f.index]
            for i in range(len(face)):
                a, b = face[i], face[(i + 1) % len(face)]
                front.add((min(a, b), max(a, b)))
        return [(proj.screen[[a, b]], False, "front" if (a, b) in front else "back")
                for a, b in self.mesh.edges]

    def info(self, w: int, h: int, r3d=None) -> dict:
        proj = self.project(w, h, r3d)
        vis = proj.visible_faces
        area = sum(Polygon(f.points).area() for f in vis if len(f.points) >= 3)
        return {"kind": f"3D: {len(self.mesh.faces)} faces, {len(vis)} visible",
                "n_vertices": len(self.mesh.vertices), "area": area, "vertices_px": proj.screen,
                "rotation": f"{self.rotation:.0f} / {self.pitch:.0f}"}

    def kind(self) -> str:
        return "3D mesh"

    def has_transform(self) -> bool:
        return (self.tx, self.ty, self.sx) != (0.0, 0.0, 1.0) or \
            (self.rotation, self.pitch, self.roll) != tuple(self.home)

    def bake(self, w: int, h: int) -> None:
        """Bake rotation + scale into the mesh vertices (position stays a placement)."""
        from graphics_engine.mesh3d import normalize_mesh, rotation_matrix
        v = self.mesh.vertices @ rotation_matrix(self.rotation, self.pitch, self.roll).T
        self.mesh = normalize_mesh(Mesh(v, self.mesh.faces, self.mesh.name))
        self.radius *= self.sx
        self.rotation = self.pitch = self.roll = 0.0
        self.sx = self.sy = 1.0
        self.home = (0.0, 0.0, 0.0)

    def reset_transform(self) -> None:
        self.tx = self.ty = 0.0
        self.rotation, self.pitch, self.roll = self.home
        self.sx = self.sy = 1.0

    def to_dict(self) -> dict:
        return {"type": "mesh3d", "name": self.name, "color": list(self.color), "source": self.source,
                "visible": self.visible, "double_sided": self.double_sided,
                "vertices": [[round(float(c), 6) for c in v] for v in self.mesh.vertices],
                "faces": [list(map(int, f)) for f in self.mesh.faces],
                "placement": {"center": list(self.center), "radius": self.radius},
                "transform": {"tx": self.tx, "ty": self.ty, "yaw": self.rotation, "pitch": self.pitch,
                              "roll": self.roll, "scale": self.sx, "home": list(self.home)}}

    @classmethod
    def from_dict(cls, d: dict) -> "SceneMesh":
        mesh, warnings = validate_mesh(Mesh(np.asarray(d["vertices"], float), d["faces"],
                                            d.get("name", "mesh")))
        pl, t = d.get("placement", {}), d.get("transform", {})
        home = tuple(t.get("home", (t.get("yaw", 0.0), t.get("pitch", 0.0), t.get("roll", 0.0))))
        sc = float(t.get("scale", 1.0))
        return cls(d.get("name", "mesh"), mesh, tuple(int(c) for c in d.get("color", (200, 200, 200))),
                   tuple(pl.get("center", (0.5, 0.5))), float(pl.get("radius", 0.38)),
                   float(t.get("tx", 0)), float(t.get("ty", 0)), float(t.get("yaw", 0)),
                   float(t.get("pitch", 0)), float(t.get("roll", 0)), sc, sc,
                   bool(d.get("visible", True)), d.get("source", "file"), warnings,
                   bool(d.get("double_sided", False)), home)


def object_from_dict(d: dict, file_resolution=None):
    if d.get("type") == "mesh3d":
        return SceneMesh.from_dict(d)
    return ScenePolygon.from_dict(d, file_resolution)


class SceneModel:
    def __init__(self, width: int, height: int, palette: list[list[int]] | None = None,
                 render3d: dict | None = None):
        self.width, self.height = int(width), int(height)
        r3d = dict(render3d or {})
        self.face_order = r3d.get("face_order", "front_to_back")
        self.r3d = Render3DSettings.from_dict(r3d)
        self.palette = [tuple(c) for c in (palette or [[255, 80, 80]])]
        self.polygons: list[ScenePolygon] = []
        self.selected: int | None = None
        self._color_i = 0

    # ---------- helpers ----------
    def next_color(self) -> tuple[int, int, int]:
        c = self.palette[self._color_i % len(self.palette)]
        self._color_i += 1
        return c

    def unique_name(self, base: str) -> str:
        names = {p.name for p in self.polygons}
        if base not in names:
            return base
        i = 2
        while f"{base} {i}" in names:
            i += 1
        return f"{base} {i}"

    @property
    def current(self) -> ScenePolygon | None:
        if self.selected is None or not 0 <= self.selected < len(self.polygons):
            return None
        return self.polygons[self.selected]

    def set_resolution(self, width: int, height: int) -> None:
        self.width, self.height = int(width), int(height)

    # ---------- adding ----------
    def add(self, sp: ScenePolygon, select: bool = True) -> ScenePolygon:
        sp.name = self.unique_name(sp.name)
        self.polygons.append(sp)
        if select:
            self.selected = len(self.polygons) - 1
        return sp

    def add_from_spec(self, spec: dict):
        if is_3d_spec(spec):
            return self.add_mesh_from_spec(spec)
        verts = polygon_from_spec(spec, self.width, self.height)
        color = tuple(spec["color"]) if "color" in spec else self.next_color()
        _, warnings = validate_vertices(verts)
        return self.add(ScenePolygon(spec.get("name", "Preset"), verts, color,
                                     source=spec.get("name", "preset"), warnings=warnings))

    def add_mesh_from_spec(self, spec: dict) -> SceneMesh:
        mesh = mesh_from_spec(spec)
        rot = spec.get("rotation3d", {})
        home = (float(rot.get("yaw", 0)), float(rot.get("pitch", 0)), float(rot.get("roll", 0)))
        color = tuple(spec["color"]) if "color" in spec else self.next_color()
        return self.add(SceneMesh(spec.get("name", mesh.name), mesh, color,
                                  tuple(spec.get("center", (0.5, 0.5))), float(spec.get("radius", 0.38)),
                                  rotation=home[0], pitch=home[1], roll=home[2], home=home,
                                  source=spec.get("name", "3d preset"),
                                  double_sided=bool(spec.get("double_sided", False))))

    def add_mesh(self, mesh: Mesh, name: str, source: str = "file", color=None,
                 rotation=(30.0, -20.0, 0.0)) -> SceneMesh:
        mesh, warnings = validate_mesh(mesh)
        return self.add(SceneMesh(name, mesh, tuple(color or self.next_color()), rotation=rotation[0],
                                  pitch=rotation[1], roll=rotation[2], home=tuple(rotation),
                                  source=source, warnings=warnings))

    def add_from_pixels(self, points, name: str = "Custom", source: str = "custom",
                        color=None) -> ScenePolygon:
        """Points in CURRENT canvas pixel coordinates (drawn on the board or typed)."""
        verts, warnings = validate_vertices(points)
        norm = verts / np.array([self.width, self.height], dtype=np.float64)
        return self.add(ScenePolygon(name, norm, tuple(color or self.next_color()),
                                     source=source, warnings=warnings))

    def add_from_normalized(self, points, name: str = "Custom", source: str = "custom",
                            color=None) -> ScenePolygon:
        verts, warnings = validate_vertices(points)
        return self.add(ScenePolygon(name, verts, tuple(color or self.next_color()),
                                     source=source, warnings=warnings))

    # ---------- editing ----------
    def remove(self, index: int | None = None) -> None:
        index = self.selected if index is None else index
        if index is None or not 0 <= index < len(self.polygons):
            return
        self.polygons.pop(index)
        if not self.polygons:
            self.selected = None
        elif self.selected is not None:
            self.selected = min(index, len(self.polygons) - 1)

    def duplicate(self) -> ScenePolygon | None:
        sp = self.current
        if sp is None:
            return None
        d = sp.to_dict()
        copy = object_from_dict(d)
        copy.source = sp.source
        copy.tx += 0.04
        copy.ty += 0.04
        copy.color = self.next_color()
        return self.add(copy)

    def clear(self) -> None:
        self.polygons.clear()
        self.selected = None

    def select(self, index: int | None) -> None:
        self.selected = index if index is None or 0 <= index < len(self.polygons) else None

    def select_next(self) -> None:
        if self.polygons:
            self.selected = 0 if self.selected is None else (self.selected + 1) % len(self.polygons)

    def move_to_top(self, index: int) -> None:
        sp = self.polygons.pop(index)
        self.polygons.append(sp)
        self.selected = len(self.polygons) - 1

    # ---------- queries (pixel space) ----------
    def pixel_polygons(self, only_selected: bool = False) -> list[Polygon]:
        """Everything to rasterize, in draw order (3D objects expand to their visible faces)."""
        items = ([self.current] if self.current is not None else []) if only_selected else self.polygons
        out = []
        for sp in items:
            if sp.visible:
                out.extend(sp.to_polygons(self.width, self.height, self.r3d, self.face_order))
        return out

    def hit_test(self, px: float, py: float) -> int | None:
        """Topmost polygon whose interior contains (px, py)."""
        for i in range(len(self.polygons) - 1, -1, -1):
            p = self.polygons[i]
            if p.visible and p.contains(px, py, self.width, self.height, self.r3d):
                return i
        return None

    def nearest_vertex(self, px: float, py: float, radius_px: float) -> int | None:
        sp = self.current
        if sp is None or sp.is_3d:  # 3D objects are reshaped by rotating, not by dragging vertices
            return None
        v = sp.pixel_vertices(self.width, self.height)
        d = np.hypot(v[:, 0] - px, v[:, 1] - py)
        i = int(np.argmin(d))
        return i if d[i] <= radius_px else None

    def move_vertex(self, vertex: int, px: float, py: float) -> None:
        sp = self.current
        if sp is None or sp.is_3d:
            return
        sp.bake(self.width, self.height)
        sp.vertices[vertex] = (px / self.width, py / self.height)

    def revalidate_current(self) -> None:
        sp = self.current
        if sp is not None and not sp.is_3d:
            try:
                sp.vertices, sp.warnings = validate_vertices(sp.vertices)
            except PolygonError as e:
                sp.warnings = [str(e)]

    # ---------- files ----------
    def to_dict(self) -> dict:
        return {"version": SCENE_VERSION, "resolution": [self.width, self.height],
                "polygons": [p.to_dict() for p in self.polygons]}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    def load(self, path: str | Path, replace: bool = True) -> list[str]:
        """Load polygons / 3D meshes from a JSON scene, or ADD a mesh from a Wavefront .obj file.
        Returns a list of per-item errors (those items are skipped)."""
        path = Path(path)
        if path.suffix.lower() == ".obj":
            self.add_mesh(load_obj(path), path.stem, "obj")
            return []
        data = json.loads(path.read_text())
        if isinstance(data, list):  # bare list of polygons
            data = {"polygons": data}
        file_res = tuple(data.get("resolution", (self.width, self.height)))
        if replace:
            self.clear()
        errors = []
        for i, d in enumerate(data.get("polygons", [])):
            try:
                self.add(object_from_dict(d, file_res))
            except (PolygonError, MeshError, KeyError, TypeError, ValueError) as e:
                errors.append(f"polygon {i} ({d.get('name', '?') if isinstance(d, dict) else '?'}): {e}")
        return errors
