import numpy as np
import pytest

from graphics_engine import Framebuffer, rasterize, rasterize_vectorized
from graphics_engine.mesh3d import (Mesh, MeshError, Render3DSettings, cube, extrude, faces_to_polygons,
                                    icosahedron, mesh_from_spec, newell_normal, octahedron, parse_obj,
                                    prism, project_mesh, pyramid, signed_volume, torus, uv_sphere,
                                    validate_mesh)
from graphics_engine.polygon import DepthPolygon
from graphics_engine.session import RasterSession, render_instant

ALL = [cube(), prism(6), pyramid(4), pyramid(3), octahedron(), icosahedron(), uv_sphere(6, 10),
       torus(), extrude([(0, 0), (4, 0), (4, 3), (2, 1), (0, 3)])]
S = Render3DSettings()


@pytest.mark.parametrize("m", ALL, ids=lambda m: m.name)
def test_meshes_closed_consistent_outward(m):
    # every edge used exactly twice, in opposite directions (closed, consistently wound)
    directed = {}
    for f in m.faces:
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            assert e not in directed, f"{m.name}: edge {e} repeated in the same direction"
            directed[e] = True
    for a, b in directed:
        assert (b, a) in directed, f"{m.name}: open edge {(a, b)}"
    assert signed_volume(m) > 0                                  # normals point outward
    assert np.max(np.linalg.norm(m.vertices, axis=1)) == pytest.approx(1.0)


def test_cube_face_on_shows_one_face_and_square():
    proj = project_mesh(cube(), 0, 0, 0, 1.0, (50, 50), 20, (200, 100, 50), S)
    vis = proj.visible_faces
    assert len(vis) == 1
    pts = vis[0].points
    w, h = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
    assert w == pytest.approx(h)
    assert w > 20 * 2 / np.sqrt(3)       # front face is nearer than the centre -> appears larger


def test_cube_rotated_shows_three_faces_and_culls_three():
    proj = project_mesh(cube(), 35, -25, 0, 1.0, (50, 50), 20, (200, 100, 50), S)
    assert len(proj.visible_faces) == 3 and len(proj.faces) == 6


def test_culling_off_keeps_all_faces():
    s = Render3DSettings(backface_culling=False)
    assert len(project_mesh(cube(), 35, -25, 0, 1, (50, 50), 20, (200, 0, 0), s).visible_faces) == 6


def test_shading_differs_per_face_and_within_range():
    proj = project_mesh(cube(), 35, -25, 0, 1.0, (50, 50), 20, (200, 200, 200), S)
    cols = {f.color for f in proj.visible_faces}
    assert len(cols) == 3
    assert all(S.ambient - 1e-9 <= f.intensity <= S.ambient + S.diffuse + 1e-9 for f in proj.faces)


def test_depth_plane_exact_at_vertices():
    proj = project_mesh(icosahedron(), 20, 30, 10, 1.0, (60, 40), 25, (255, 0, 0), S)
    for f in proj.faces:
        a, b, c = f.depth_plane
        face = icosahedron().faces[f.index]
        z = proj.camera[face][:, 2]
        assert np.allclose(a * f.points[:, 0] + b * f.points[:, 1] + c, 1 / z, atol=1e-9)


def test_zbuffer_order_independent():
    # torus: front faces overlap the far side of the ring, the Z-buffer must resolve it
    proj = project_mesh(torus(), 10, -20, 0, 1.0, (48, 32), 26, (0, 180, 255), S)
    polys_a = faces_to_polygons(proj, "t", "front_to_back")
    polys_b = faces_to_polygons(proj, "t", "back_to_front")
    fa, fb = Framebuffer(96, 64), Framebuffer(96, 64)
    for p in polys_a:
        rasterize(p, fa)
    for p in polys_b:
        rasterize(p, fb)
    assert np.array_equal(fa.pixels, fb.pixels)
    assert np.allclose(fa.depth, fb.depth)


def test_front_to_back_rejects_hidden_pixels():
    proj = project_mesh(torus(), 10, -20, 0, 1.0, (48, 32), 26, (0, 180, 255), S)
    polys = faces_to_polygons(proj, "t", "front_to_back")
    fb = Framebuffer(96, 64)
    covered = written = 0
    for p in polys:
        st = rasterize(p, fb)
        written += st.pixels
    from graphics_engine import scanline_steps
    covered = sum(s.pixels for p in polys for s in scanline_steps(p, 96, 64))
    assert written < covered                    # some pixels lost the depth test


def test_scanline_vectorized_session_identical_for_3d():
    proj = project_mesh(icosahedron(), 25, -20, 0, 1.0, (48, 32), 26, (255, 120, 0), S)
    polys = faces_to_polygons(proj, "ico")
    a, b, c = Framebuffer(96, 64), Framebuffer(96, 64), Framebuffer(96, 64)
    for p in polys:
        rasterize(p, a)
        rasterize_vectorized(p, b)
    RasterSession(polys, c).run_to_end()
    assert np.array_equal(a.pixels, b.pixels) and np.array_equal(a.pixels, c.pixels)
    d = Framebuffer(96, 64)
    render_instant(polys, d)
    assert np.array_equal(a.pixels, d.pixels)


def test_2d_polygon_unaffected_by_depth():
    from graphics_engine import Polygon
    fb = Framebuffer(20, 20)
    rasterize(Polygon.rectangle(2, 2, 10, 10, (9, 9, 9)), fb)
    assert fb.count((9, 9, 9)) == 100 and fb.depth.max() == 0


def test_depth_image_and_clear():
    proj = project_mesh(cube(), 35, -25, 0, 1.0, (48, 32), 26, (200, 200, 200), S)
    fb = Framebuffer(96, 64)
    for p in faces_to_polygons(proj, "c"):
        rasterize(p, fb)
    img = fb.depth_image()
    assert img.shape == (64, 96, 3) and img.max() > 0
    fb.clear()
    assert fb.depth.max() == 0


def test_specs_and_obj():
    for spec in [{"type": "cube"}, {"type": "prism", "sides": 5}, {"type": "torus"},
                 {"type": "extrude", "points": [[0, 0], [2, 0], [1, 2]]},
                 {"type": "mesh", "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                  "faces": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]}]:
        m = mesh_from_spec(spec)
        assert len(m.faces) >= 4
    obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1/1/1 4/1/1 3/1/1\nf -3 -2 -1\n"
    m = parse_obj(obj)
    assert len(m.vertices) == 4 and len(m.faces) == 4
    with pytest.raises(MeshError):
        mesh_from_spec({"type": "blob"})
    with pytest.raises(MeshError):
        parse_obj("# nothing")


@pytest.mark.parametrize("v,f", [([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]),
                                 ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 9]]),
                                 ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1]])])
def test_validate_mesh_errors(v, f):
    with pytest.raises(MeshError):
        validate_mesh(Mesh(np.array(v, float), f))


def test_scale_clamped_in_front_of_camera():
    proj = project_mesh(cube(), 30, 30, 0, 50.0, (48, 32), 26, (200, 0, 0), S)
    assert np.all(proj.camera[:, 2] > 0)


def test_depth_polygon_is_polygon():
    proj = project_mesh(cube(), 35, -25, 0, 1.0, (48, 32), 26, (200, 0, 0), S)
    polys = faces_to_polygons(proj, "Cube")
    assert all(isinstance(p, DepthPolygon) for p in polys)
    assert polys[0].name.startswith("Cube face") and polys[0].face_count == 3


def test_triangulate_concave_face_area():
    pytest.importorskip("panda3d")
    from virtual_lab.specimen import triangulate
    star = extrude([(0, 1), (0.22, 0.31), (0.95, 0.31), (0.36, -0.12), (0.59, -0.81), (0, -0.38),
                    (-0.59, -0.81), (-0.36, -0.12), (-0.95, 0.31), (-0.22, 0.31)], 0.5)
    for face in star.faces[:2]:                                 # the two concave caps
        pts = star.vertices[face]
        tris = triangulate(pts)
        assert len(tris) == len(face) - 2
        total = sum(np.linalg.norm(np.cross(pts[b] - pts[a], pts[c] - pts[a])) / 2 for a, b, c in tris)
        assert total == pytest.approx(np.linalg.norm(newell_normal(pts)) / 2)
