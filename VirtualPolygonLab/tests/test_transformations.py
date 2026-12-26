import math

import numpy as np
import pytest

from graphics_engine import Framebuffer, Polygon, rasterize
from graphics_engine import transformations as T


def test_translation():
    out = T.apply(T.translation(5, -3), np.array([[0, 0], [1, 2]]))
    assert np.allclose(out, [[5, -3], [6, -1]])


def test_rotation_90_about_origin():
    out = T.apply(T.rotation(90), np.array([[1.0, 0.0]]))
    assert np.allclose(out, [[0, 1]])     # +x -> +y (clockwise on a y-down screen)


def test_rotation_about_center_keeps_center():
    out = T.apply(T.rotation(37, (10, 20)), np.array([[10.0, 20.0]]))
    assert np.allclose(out, [[10, 20]])


def test_scaling_about_center():
    out = T.apply(T.scaling(2, 3, (1, 1)), np.array([[2.0, 2.0]]))
    assert np.allclose(out, [[3, 4]])


def test_compose_order():
    m = T.compose(T.translation(10, 0), T.scaling(2))   # translate first, then scale
    assert np.allclose(T.apply(m, np.array([[1.0, 0.0]])), [[22, 0]])


def test_inverse_round_trip():
    m = T.compose(T.rotation(33), T.scaling(1.7, 0.4), T.translation(5, 9))
    p = np.random.default_rng(0).uniform(-50, 50, (10, 2))
    assert np.allclose(T.apply(np.linalg.inv(m), T.apply(m, p)), p)


def test_polygon_methods_preserve_area_and_centroid():
    sq = Polygon.rectangle(0, 0, 10, 10)
    r = sq.rotate(45)
    assert r.area() == pytest.approx(100)
    assert r.centroid() == pytest.approx((5, 5))
    assert sq.scale(2).area() == pytest.approx(400)
    assert sq.scale(2).centroid() == pytest.approx((5, 5))
    assert sq.translate(3, 4).centroid() == pytest.approx((8, 9))
    assert np.allclose(sq.vertices[0], [0, 0])          # original untouched


def test_rotated_square_pixel_count():
    poly = Polygon.rectangle(30, 30, 40, 40).rotate(30)
    fb = Framebuffer(100, 100)
    s = rasterize(poly, fb)
    assert abs(s.pixels - 1600) / 1600 < 0.02


def test_translate_moves_pixels_exactly():
    base = Polygon.regular(5, 30, 30, 20)
    a, b = Framebuffer(100, 100), Framebuffer(100, 100)
    rasterize(base, a)
    rasterize(base.translate(25, 17), b)
    ma, mb = a.mask_of(base.color), b.mask_of(base.color)
    assert np.array_equal(np.roll(np.roll(ma, 17, axis=0), 25, axis=1), mb)
