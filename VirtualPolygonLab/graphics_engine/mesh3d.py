"""3D meshes for the rasterizer: build, rotate, cull, shade and project.

Pipeline for one object (all on the CPU, NumPy only):

  model vertices (unit sphere)
    -> scale + rotate (yaw about y, pitch about x, roll about z)
    -> camera space: z_cam = z + D   (camera at the origin looking down +z)
    -> back-face culling: keep faces whose outward normal points at the camera
    -> flat shading:  intensity = ambient + diffuse * max(0, n . L)
    -> perspective projection to canvas pixels
    -> each visible face becomes a 2D polygon that the SAME scan-line
       algorithm (GET/AET) fills, with a per-pixel Z-buffer test.

Depth: under perspective, 1/z is an affine function of screen position on a
planar face, so every face carries a plane  1/z = a*px + b*py + c  that the
fill step evaluates at pixel centres (larger 1/z = nearer).

Model axes: x right, y up, z away from the viewer. Faces are wound so the
Newell normal (right-hand rule) points out of the solid.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class MeshError(ValueError):
    """Raised for meshes that cannot be rendered."""


@dataclass
class Mesh:
    vertices: np.ndarray                 # (N, 3)
    faces: list[list[int]]
    name: str = "mesh"

    @property
    def edges(self) -> list[tuple[int, int]]:
        seen, out = set(), []
        for f in self.faces:
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                k = (min(a, b), max(a, b))
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        return out


@dataclass
class ProjectedFace:
    index: int
    points: np.ndarray                   # (n, 2) canvas pixels
    depth_plane: tuple[float, float, float]
    depth: float                         # mean camera-space z (for sorting / display)
    color: tuple[int, int, int]
    intensity: float
    visible: bool


# ------------------------------------------------------------------ geometry helpers
def newell_normal(pts: np.ndarray) -> np.ndarray:
    nxt = np.roll(pts, -1, axis=0)
    n = np.array([np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])),
                  np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])),
                  np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1]))])
    return n


def signed_volume(mesh: Mesh) -> float:
    v = mesh.vertices
    vol = 0.0
    for f in mesh.faces:
        p0 = v[f[0]]
        for i in range(1, len(f) - 1):
            vol += np.dot(p0, np.cross(v[f[i]], v[f[i + 1]]))
    return vol / 6.0


def normalize_mesh(mesh: Mesh) -> Mesh:
    """Centre on the bounding-box centre and scale so the farthest vertex is at radius 1."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    c = (v.min(axis=0) + v.max(axis=0)) / 2
    v = v - c
    r = float(np.max(np.linalg.norm(v, axis=1)))
    if r <= 1e-12:
        raise MeshError("all vertices are at the same point")
    return Mesh(v / r, [list(f) for f in mesh.faces], mesh.name)


def orient_outward(mesh: Mesh, ref: np.ndarray | None = None) -> Mesh:
    """Flip faces whose normal points towards `ref` (default: mesh centroid).
    Correct for convex solids; other builders set their winding explicitly."""
    v = mesh.vertices
    faces = []
    for i, f in enumerate(mesh.faces):
        pts = v[f]
        r = mesh.vertices.mean(axis=0) if ref is None else ref[i]
        if np.dot(newell_normal(pts), pts.mean(axis=0) - r) < 0:
            f = f[::-1]
        faces.append(list(f))
    return Mesh(v, faces, mesh.name)


def fix_winding(mesh: Mesh) -> Mesh:
    """Reverse every face if the solid is inside-out (negative signed volume)."""
    if signed_volume(mesh) < 0:
        return Mesh(mesh.vertices, [f[::-1] for f in mesh.faces], mesh.name)
    return mesh


def validate_mesh(mesh: Mesh) -> tuple[Mesh, list[str]]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise MeshError("a 3D mesh needs at least 4 vertices given as [x, y, z]")
    if not np.all(np.isfinite(v)):
        raise MeshError("vertices must be finite numbers")
    if not mesh.faces:
        raise MeshError("a 3D mesh needs at least one face")
    faces = []
    for k, f in enumerate(mesh.faces):
        f = [int(i) for i in f]
        if len(f) < 3:
            raise MeshError(f"face {k} has fewer than 3 vertices")
        if min(f) < 0 or max(f) >= len(v):
            raise MeshError(f"face {k} uses a vertex index outside 0..{len(v) - 1}")
        if np.linalg.norm(newell_normal(v[f])) < 1e-12:
            raise MeshError(f"face {k} has zero area")
        faces.append(f)
    m = normalize_mesh(Mesh(v, faces, mesh.name))
    warnings = []
    for k, f in enumerate(m.faces):
        pts = m.vertices[f]
        n = newell_normal(pts)
        n = n / np.linalg.norm(n)
        if np.max(np.abs((pts - pts.mean(axis=0)) @ n)) > 1e-3:
            warnings.append(f"face {k} is not planar; its depth is approximated")
            break
    return m, warnings


# ------------------------------------------------------------------ builders
def _ngon(n: int, y: float, r: float = 1.0, phase: float = 0.0) -> list[list[float]]:
    return [[r * math.cos(phase + 2 * math.pi * i / n), y, r * math.sin(phase + 2 * math.pi * i / n)]
            for i in range(n)]


def cube() -> Mesh:
    return box(2, 2, 2, "cube")


def box(w: float, h: float, d: float, name: str = "box") -> Mesh:
    x, y, z = w / 2, h / 2, d / 2
    v = np.array([[sx * x, sy * y, sz * z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return normalize_mesh(orient_outward(Mesh(v, faces, name)))


def prism(n: int, height: float = 1.6, name: str = "prism") -> Mesh:
    if n < 3:
        raise MeshError("a prism needs at least 3 sides")
    v = np.array(_ngon(n, -height / 2) + _ngon(n, height / 2), float)
    faces = [list(range(n)), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return normalize_mesh(orient_outward(Mesh(v, faces, name)))


def pyramid(n: int = 4, name: str = "pyramid") -> Mesh:
    if n < 3:
        raise MeshError("a pyramid needs at least 3 base sides")
    v = np.array(_ngon(n, -0.7, phase=math.pi / n) + [[0, 1.0, 0]], float)
    faces = [list(range(n))] + [[i, (i + 1) % n, n] for i in range(n)]
    return normalize_mesh(orient_outward(Mesh(v, faces, name)))


def octahedron() -> Mesh:
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = [[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0], [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]]
    return normalize_mesh(orient_outward(Mesh(v, faces, "octahedron")))


def icosahedron() -> Mesh:
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
             [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
             [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    return normalize_mesh(orient_outward(Mesh(v, faces, "icosahedron")))


def uv_sphere(stacks: int = 8, slices: int = 12) -> Mesh:
    v = [[0, 1, 0]]
    for i in range(1, stacks):
        phi = math.pi * i / stacks
        v += _ngon(slices, math.cos(phi), math.sin(phi))
    v.append([0, -1, 0])
    v = np.array(v, float)
    bottom = len(v) - 1
    faces = [[0, 1 + (j + 1) % slices, 1 + j] for j in range(slices)]
    for i in range(stacks - 2):
        a, b = 1 + i * slices, 1 + (i + 1) * slices
        faces += [[a + j, a + (j + 1) % slices, b + (j + 1) % slices, b + j] for j in range(slices)]
    last = 1 + (stacks - 2) * slices
    faces += [[bottom, last + j, last + (j + 1) % slices] for j in range(slices)]
    return normalize_mesh(orient_outward(Mesh(v, faces, "sphere")))


def torus(major: float = 1.0, minor: float = 0.4, seg_major: int = 16, seg_minor: int = 8) -> Mesh:
    v = []
    for i in range(seg_major):
        a = 2 * math.pi * i / seg_major
        for j in range(seg_minor):
            b = 2 * math.pi * j / seg_minor
            r = major + minor * math.cos(b)
            v.append([r * math.cos(a), minor * math.sin(b), r * math.sin(a)])
    faces, refs = [], []
    for i in range(seg_major):
        for j in range(seg_minor):
            i2, j2 = (i + 1) % seg_major, (j + 1) % seg_minor
            faces.append([i * seg_minor + j, i * seg_minor + j2, i2 * seg_minor + j2, i2 * seg_minor + j])
            a = 2 * math.pi * (i + 0.5) / seg_major
            refs.append([major * math.cos(a), 0, major * math.sin(a)])  # tube centre
    m = orient_outward(Mesh(np.array(v, float), faces, "torus"), np.array(refs, float))
    return normalize_mesh(m)


def extrude(points: list[tuple[float, float]], depth: float = 0.6, name: str = "extrusion") -> Mesh:
    """Extrude any simple 2D polygon (x right, y up), convex or concave, into a solid."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        raise MeshError("extrusion needs at least 3 points")
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    n = len(p)
    v = np.vstack([np.c_[p[:, 0], p[:, 1], np.full(n, -depth / 2)],
                   np.c_[p[:, 0], p[:, 1], np.full(n, depth / 2)]])
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))]
    faces += [[i, n + i, n + (i + 1) % n, (i + 1) % n] for i in range(n)]
    return normalize_mesh(fix_winding(Mesh(v, faces, name)))


def mesh_from_spec(spec: dict) -> Mesh:
    kind = spec.get("type")
    builders = {
        "cube": lambda: cube(),
        "box": lambda: box(*spec.get("size", [2, 1.2, 1.2])),
        "prism": lambda: prism(int(spec.get("sides", 6)), float(spec.get("height", 1.6))),
        "cylinder": lambda: prism(int(spec.get("sides", 20)), float(spec.get("height", 1.6)), "cylinder"),
        "pyramid": lambda: pyramid(int(spec.get("sides", 4))),
        "octahedron": octahedron,
        "icosahedron": icosahedron,
        "sphere": lambda: uv_sphere(int(spec.get("stacks", 8)), int(spec.get("slices", 12))),
        "torus": lambda: torus(float(spec.get("major", 1.0)), float(spec.get("minor", 0.4)),
                               int(spec.get("seg_major", 16)), int(spec.get("seg_minor", 8))),
        "extrude": lambda: extrude(spec["points"], float(spec.get("depth", 0.6))),
        "mesh": lambda: validate_mesh(Mesh(np.asarray(spec["vertices"], float), spec["faces"]))[0],
    }
    if kind not in builders:
        raise MeshError(f"unknown 3D preset type {kind!r}")
    m = builders[kind]()
    m.name = spec.get("name", m.name)
    return m


def is_3d_spec(spec: dict) -> bool:
    return spec.get("type") in {"cube", "box", "prism", "cylinder", "pyramid", "octahedron",
                                "icosahedron", "sphere", "torus", "extrude", "mesh"}


def parse_obj(text: str, name: str = "obj") -> Mesh:
    """Minimal Wavefront OBJ reader: 'v x y z' and 'f a b c ...' (a may be a/b/c, negative ok)."""
    verts, faces = [], []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idx = []
            for tok in parts[1:]:
                i = int(re.split(r"/", tok)[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            faces.append(idx)
    if not verts or not faces:
        raise MeshError("no 'v' / 'f' lines found in the OBJ file")
    m, _ = validate_mesh(Mesh(np.array(verts, float), faces, name))
    return m


def load_obj(path: str | Path) -> Mesh:
    p = Path(path)
    return parse_obj(p.read_text(), p.stem)


# ------------------------------------------------------------------ transform + project
def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return rz @ rx @ ry


@dataclass
class Render3DSettings:
    camera_distance: float = 4.0
    near: float = 0.25
    light_direction: tuple = (-0.45, 0.6, -0.65)   # towards the light, camera space
    ambient: float = 0.28
    diffuse: float = 0.72
    backface_culling: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "Render3DSettings":
        d = dict(d or {})
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "light_direction" in keep:
            keep["light_direction"] = tuple(keep["light_direction"])
        return cls(**keep)


@dataclass
class Projection:
    screen: np.ndarray                   # (N, 2) every vertex in canvas pixels
    camera: np.ndarray                   # (N, 3) camera-space vertices
    faces: list[ProjectedFace] = field(default_factory=list)

    @property
    def visible_faces(self) -> list[ProjectedFace]:
        return [f for f in self.faces if f.visible]


def _depth_plane(xy: np.ndarray, inv_z: np.ndarray) -> tuple[float, float, float]:
    """Solve 1/z = a*x + b*y + c using the best-conditioned vertex triple."""
    n = len(xy)
    best, tri = -1.0, (0, 1, 2)
    for j in range(1, n - 1):
        for k in range(j + 1, n):
            area = abs((xy[j, 0] - xy[0, 0]) * (xy[k, 1] - xy[0, 1])
                       - (xy[k, 0] - xy[0, 0]) * (xy[j, 1] - xy[0, 1]))
            if area > best:
                best, tri = area, (0, j, k)
    if best < 1e-9:  # face seen edge-on: constant depth is good enough (it covers ~no pixels)
        return 0.0, 0.0, float(inv_z.mean())
    A = np.c_[xy[list(tri)], np.ones(3)]
    a, b, c = np.linalg.solve(A, inv_z[list(tri)])
    return float(a), float(b), float(c)


def project_mesh(mesh: Mesh, yaw: float, pitch: float, roll: float, scale: float,
                 center_px: tuple[float, float], radius_px: float, color: tuple[int, int, int],
                 settings: Render3DSettings, double_sided: bool = False) -> Projection:
    D = settings.camera_distance
    s = min(scale, D - settings.near - 1e-6)                       # keep every vertex in front
    cam = (mesh.vertices * s) @ rotation_matrix(yaw, pitch, roll).T
    cam = cam + np.array([0.0, 0.0, D])
    z = cam[:, 2]
    f = D * radius_px
    screen = np.c_[center_px[0] + f * cam[:, 0] / z, center_px[1] - f * cam[:, 1] / z]

    light = np.asarray(settings.light_direction, dtype=np.float64)
    light = light / np.linalg.norm(light)
    base = np.asarray(color, dtype=np.float64)
    out = Projection(screen, cam)
    for i, face in enumerate(mesh.faces):
        pts = cam[face]
        n = newell_normal(pts)
        nl = np.linalg.norm(n)
        if nl < 1e-12:
            continue
        n /= nl
        facing = float(np.dot(n, pts.mean(axis=0)))               # camera at origin
        visible = facing < 0 or double_sided or not settings.backface_culling
        lit_n = n if facing < 0 else -n                            # light the side we see
        inten = settings.ambient + settings.diffuse * max(0.0, float(np.dot(lit_n, light)))
        shaded = tuple(int(c) for c in np.clip(base * inten, 0, 255))
        xy = screen[face]
        out.faces.append(ProjectedFace(i, xy, _depth_plane(xy, 1.0 / z[face]),
                                       float(z[face].mean()), shaded, inten, visible))
    return out


def faces_to_polygons(proj: Projection, object_name: str, order: str = "front_to_back"):
    """Visible projected faces -> DepthPolygons for the scan-line rasterizer.

    order: 'front_to_back' (the Z-buffer visibly rejects hidden pixels),
           'back_to_front' (painter's order) or 'model' (as listed in the mesh).
    """
    from .polygon import DepthPolygon

    faces = proj.visible_faces
    if order == "front_to_back":
        faces = sorted(faces, key=lambda f: f.depth)
    elif order == "back_to_front":
        faces = sorted(faces, key=lambda f: -f.depth)
    out = []
    for k, f in enumerate(faces):
        out.append(DepthPolygon(f.points, f.color, f"{object_name} face {f.index + 1}", f.depth_plane,
                                f.index, object_name, len(faces), f.depth))
    return out
