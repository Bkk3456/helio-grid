import numpy as np
import pytest

from graphics_engine.polygon_io import (PolygonError, classify, clean_vertices,
                                        is_self_intersecting, parse_vertices_text,
                                        point_in_polygon, polygon_from_spec, validate_vertices)
from virtual_lab.config import load_presets, load_settings


@pytest.mark.parametrize("text", ["10,20; 30,40; 50,10", "(10 20) (30 40) (50 10)",
                                  "10 20\n30 40\n50 10", "[[10,20],[30,40],[50,10]]"])
def test_parse_formats(text):
    assert parse_vertices_text(text) == [(10, 20), (30, 40), (50, 10)]


def test_parse_decimals_negative():
    assert parse_vertices_text("-1.5,2e1; .5,3") == [(-1.5, 20.0), (0.5, 3.0)]


@pytest.mark.parametrize("bad", ["", "abc", "1,2;3"])
def test_parse_errors(bad):
    with pytest.raises(PolygonError):
        parse_vertices_text(bad)


def test_clean_removes_duplicates_and_collinear():
    v = clean_vertices([(0, 0), (0, 0), (5, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
    assert len(v) == 4


@pytest.mark.parametrize("pts", [[(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], [(1, 1)] * 5])
def test_validate_rejects(pts):
    with pytest.raises(PolygonError):
        validate_vertices(pts)


def test_validate_warnings():
    _, w = validate_vertices([(0, 0), (10, 0), (10, 10), (5, 3), (0, 10)])
    assert w == ["concave polygon"]
    _, w = validate_vertices([(0, 0), (10, 10), (10, 0), (0, 10)])
    assert "self-intersecting" in w[0]
    _, w = validate_vertices([(0, 0), (10, 0), (0, 10)])
    assert w == []


def test_classify_and_self_intersection():
    bowtie = np.array([(0, 0), (10, 10), (10, 0), (0, 10)], float)
    assert is_self_intersecting(bowtie) and classify(bowtie) == "self-intersecting"
    assert classify(np.array([(0, 0), (4, 0), (4, 4), (0, 4)], float)) == "convex"


def test_point_in_polygon():
    sq = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], float)
    assert point_in_polygon(5, 5, sq) and not point_in_polygon(15, 5, sq)


def test_every_configured_preset_builds_at_every_resolution():
    from graphics_engine.mesh3d import is_3d_spec, mesh_from_spec
    cfg = load_settings()
    for spec in load_presets(cfg):
        if is_3d_spec(spec):
            m = mesh_from_spec(spec)
            assert len(m.faces) >= 4, spec["name"]
            continue
        for w, h in cfg.canvas.resolutions:
            v = polygon_from_spec(spec, w, h)
            assert len(v) >= 3
            assert np.all(v >= -1e-9) and np.all(v <= 1 + 1e-9), spec["name"]


def test_regular_spec_looks_round_on_wide_canvas():
    v = polygon_from_spec({"type": "regular", "sides": 4, "radius": 0.4, "rotation": 45}, 200, 100)
    px = v * [200, 100]
    w, h = np.ptp(px[:, 0]), np.ptp(px[:, 1])
    assert w == pytest.approx(h)


def test_pixels_spec_scales_with_reference():
    v = polygon_from_spec({"type": "pixels", "reference": [100, 50],
                           "vertices": [[10, 5], [90, 5], [50, 45]]}, 400, 200)
    assert np.allclose(v[0], [0.1, 0.1])


def test_unknown_spec_type():
    with pytest.raises(PolygonError):
        polygon_from_spec({"type": "blob"}, 10, 10)
