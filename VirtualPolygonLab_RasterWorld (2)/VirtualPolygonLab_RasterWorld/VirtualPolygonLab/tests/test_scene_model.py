import json

import numpy as np
import pytest

from graphics_engine import Framebuffer, rasterize
from graphics_engine.polygon_io import PolygonError
from virtual_lab.scene_model import SceneModel


def scene(w=96, h=64):
    return SceneModel(w, h, [[255, 0, 0], [0, 255, 0], [0, 0, 255]])


def test_add_typed_pixels_roundtrip():
    s = scene()
    sp = s.add_from_pixels([(10, 10), (50, 12), (30, 50)], "Typed", "typed")
    assert np.allclose(s.current.pixel_vertices(96, 64), [(10, 10), (50, 12), (30, 50)])
    assert sp.color == (255, 0, 0)


def test_invalid_user_polygon_rejected():
    with pytest.raises(PolygonError):
        scene().add_from_pixels([(0, 0), (5, 5), (10, 10)])


def test_unique_names_and_palette_cycle():
    s = scene()
    a = s.add_from_pixels([(0, 0), (9, 0), (0, 9)], "Custom")
    b = s.add_from_pixels([(0, 0), (9, 0), (0, 9)], "Custom")
    assert (a.name, b.name) == ("Custom", "Custom 2")
    assert a.color != b.color


def test_resolution_independent():
    s = scene()
    s.add_from_pixels([(12, 8), (84, 8), (48, 56)])
    s.set_resolution(192, 128)
    assert np.allclose(s.current.pixel_vertices(192, 128), [(24, 16), (168, 16), (96, 112)])


def test_transform_rotate_about_centroid_and_bake():
    s = scene()
    sp = s.add_from_pixels([(20, 20), (60, 20), (60, 40), (20, 40)])
    sp.rotation = 90
    c_before = sp.to_polygon(96, 64).centroid()
    assert c_before == pytest.approx((40, 30))
    before = sp.pixel_vertices(96, 64).copy()
    sp.bake(96, 64)
    assert not sp.has_transform()
    assert np.allclose(sp.pixel_vertices(96, 64), before)


def test_translate_moves_pixels():
    s = scene()
    sp = s.add_from_pixels([(10, 10), (30, 10), (20, 30)])
    sp.tx, sp.ty = 0.25, 0.5
    assert np.allclose(sp.pixel_vertices(96, 64)[0], (34, 42))


def test_hit_test_topmost_and_vertex_pick():
    s = scene()
    s.add_from_pixels([(0, 0), (60, 0), (60, 60), (0, 60)], "big")
    s.add_from_pixels([(20, 20), (40, 20), (40, 40), (20, 40)], "small")
    assert s.hit_test(30, 30) == 1
    assert s.hit_test(5, 5) == 0
    assert s.hit_test(90, 62) is None
    s.select(1)
    assert s.nearest_vertex(41, 21, 2.0) == 1
    assert s.nearest_vertex(30, 30, 2.0) is None


def test_move_vertex_bakes_transform():
    s = scene()
    sp = s.add_from_pixels([(10, 10), (30, 10), (20, 30)])
    sp.tx = 0.1
    s.move_vertex(2, 50, 50)
    assert not sp.has_transform()
    assert np.allclose(sp.pixel_vertices(96, 64)[2], (50, 50))
    assert np.allclose(sp.pixel_vertices(96, 64)[0], (10 + 9.6, 10))


def test_remove_duplicate_clear_select():
    s = scene()
    for _ in range(3):
        s.add_from_pixels([(0, 0), (9, 0), (0, 9)])
    s.duplicate()
    assert len(s.polygons) == 4 and s.selected == 3
    s.remove()
    assert len(s.polygons) == 3 and s.selected == 2
    s.select_next()
    assert s.selected == 0
    s.clear()
    assert s.current is None
    s.remove()  # no-op


def test_save_load_roundtrip(tmp_path):
    s = scene()
    sp = s.add_from_pixels([(10, 10), (50, 12), (30, 50)], "A")
    sp.rotation, sp.sx = 30, 1.5
    s.add_from_pixels([(60, 5), (90, 5), (90, 30), (75, 15), (60, 30)], "B")
    p = s.save(tmp_path / "scene.json")
    t = scene()
    assert t.load(p) == []
    assert [x.name for x in t.polygons] == ["A", "B"]
    for a, b in zip(s.polygons, t.polygons):
        assert np.allclose(a.pixel_vertices(96, 64), b.pixel_vertices(96, 64), atol=1e-4)


def test_load_pixel_units_and_bad_entries(tmp_path):
    f = tmp_path / "hand.json"
    f.write_text(json.dumps({"resolution": [100, 50], "polygons": [
        {"name": "px", "units": "pixels", "vertices": [[10, 5], [90, 5], [50, 45]], "color": [1, 2, 3]},
        {"name": "bad", "vertices": [[0, 0], [1, 1]]}]}))
    s = scene()
    errors = s.load(f)
    assert len(s.polygons) == 1 and len(errors) == 1
    assert np.allclose(s.polygons[0].vertices[0], [0.1, 0.1])


def test_scene_renders_through_engine():
    s = scene()
    s.add_from_pixels([(10, 10), (50, 12), (30, 50)])
    fb = Framebuffer(96, 64)
    for p in s.pixel_polygons():
        rasterize(p, fb)
    assert fb.count((255, 0, 0)) > 0


# ---------------------------------------------------------------- 3D objects
from graphics_engine.polygon import DepthPolygon
from virtual_lab.scene_model import SceneMesh


def scene3d():
    s = SceneModel(96, 64, [[200, 120, 40], [0, 160, 255]], {"camera_distance": 4.0})
    s.add_from_spec({"name": "Cube", "type": "cube", "rotation3d": {"yaw": 35, "pitch": -25}})
    return s


def test_add_3d_preset_expands_to_faces():
    s = scene3d()
    sp = s.current
    assert isinstance(sp, SceneMesh) and sp.is_3d
    polys = s.pixel_polygons()
    assert len(polys) == 3 and all(isinstance(p, DepthPolygon) for p in polys)


def test_3d_mixed_with_2d_and_selection():
    s = scene3d()
    s.add_from_pixels([(2, 2), (20, 2), (2, 20)], "tri")
    assert len(s.pixel_polygons()) == 4
    assert s.hit_test(48, 32) == 0                  # centre of the cube
    s.select(0)
    assert s.nearest_vertex(48, 32, 50) is None      # no vertex dragging on meshes
    assert len(s.pixel_polygons(only_selected=True)) == 3


def test_3d_transform_reset_bake():
    s = scene3d()
    sp = s.current
    sp.tx, sp.rotation, sp.sx = 0.1, 80, 1.3
    assert sp.has_transform()
    sp.reset_transform()
    assert (sp.rotation, sp.pitch) == (35, -25) and not sp.has_transform()
    sp.rotation = 60
    before = [p.vertices.copy() for p in s.pixel_polygons()]
    sp.bake(96, 64)
    after = [p.vertices for p in s.pixel_polygons()]
    assert len(before) == len(after)
    assert np.allclose(sorted(map(tuple, np.vstack(before).round(4))),
                       sorted(map(tuple, np.vstack(after).round(4))))


def test_3d_outline_front_and_back_edges():
    s = scene3d()
    roles = [r for _, _, r in s.current.outline(96, 64, s.r3d)]
    assert len(roles) == 12 and roles.count("front") == 9 and roles.count("back") == 3


def test_3d_save_load_duplicate_obj(tmp_path):
    s = scene3d()
    s.current.rotation = 50
    s.add_from_pixels([(2, 2), (20, 2), (2, 20)], "tri")
    p = s.save(tmp_path / "scene.json")
    t = SceneModel(96, 64, [[1, 2, 3]], {"camera_distance": 4.0})
    assert t.load(p) == []
    assert t.polygons[0].is_3d and not t.polygons[1].is_3d
    for a, b in zip(s.pixel_polygons(), t.pixel_polygons()):
        assert np.allclose(a.vertices, b.vertices, atol=1e-3)
    t.select(0)
    assert t.duplicate().is_3d
    obj = tmp_path / "tet.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    n = len(t.polygons)
    assert t.load(obj) == [] and len(t.polygons) == n + 1 and t.current.name == "tet"


def test_bad_mesh_in_scene_file_skipped(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"polygons": [{"type": "mesh3d", "vertices": [[0, 0, 0]], "faces": [[0]]}]}))
    s = SceneModel(96, 64)
    errors = s.load(f)
    assert len(errors) == 1 and s.polygons == []
