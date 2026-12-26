import numpy as np
import pytest

from graphics_engine import Framebuffer, Polygon, rasterize, rasterize_vectorized
from helpers import reference_mask

RED = (255, 0, 0)


@pytest.mark.parametrize("fn", [rasterize, rasterize_vectorized])
def test_spec_triangle_matches_reference(fn):
    poly = Polygon.triangle((200, 100), (100, 300), (300, 300), RED)
    fb = Framebuffer(800, 600)
    stats = fn(poly, fb)
    mask = fb.mask_of(RED)
    assert np.array_equal(mask, reference_mask(poly, 800, 600))
    assert stats.pixels == mask.sum()
    # pixel count close to geometric area (20000)
    assert abs(mask.sum() - poly.area()) / poly.area() < 0.01


def test_triangle_rows_and_inside_outside():
    poly = Polygon.triangle((200, 100), (100, 300), (300, 300), RED)
    fb = Framebuffer(800, 600)
    rasterize(poly, fb)
    rows = np.nonzero(fb.mask_of(RED).any(axis=1))[0]
    # row 100 (centre y=100.5) spans x 199.75..200.25 -> no pixel centre inside
    assert rows.min() == 101 and rows.max() == 299      # bottom edge y=300 excluded
    assert fb.get_pixel(200, 250) == RED                # inside
    assert fb.get_pixel(110, 120) == (0, 0, 0)          # outside, top-left
    assert fb.get_pixel(200, 300) == (0, 0, 0)          # on bottom edge -> not filled


def test_shared_edge_no_gap_no_overlap():
    a = Polygon.triangle((10, 10), (90, 10), (10, 90))
    b = Polygon.triangle((90, 10), (90, 90), (10, 90))
    fb = Framebuffer(100, 100)
    count = np.zeros((100, 100), dtype=int)
    for p in (a, b):
        fb.clear()
        rasterize(p, fb, color=(1, 1, 1))
        count += fb.mask_of((1, 1, 1))
    assert count.max() == 1                              # no pixel drawn twice
    assert count.sum() == 80 * 80                        # union == square, no gaps


def test_degenerate_triangle_draws_nothing():
    fb = Framebuffer(50, 50)
    s = rasterize(Polygon.triangle((5, 5), (20, 20), (35, 35)), fb)
    assert s.pixels == 0 and fb.count(RED) == 0
