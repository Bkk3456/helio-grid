import numpy as np
import pytest

from graphics_engine import Framebuffer, Polygon, rasterize, rasterize_vectorized

BLUE = (0, 160, 255)


@pytest.mark.parametrize("fn", [rasterize, rasterize_vectorized])
def test_axis_aligned_rectangle_exact(fn):
    fb = Framebuffer(64, 64)
    stats = fn(Polygon.rectangle(10, 10, 20, 30, BLUE), fb)
    mask = fb.mask_of(BLUE)
    expected = np.zeros_like(mask)
    expected[10:40, 10:30] = True
    assert np.array_equal(mask, expected)
    assert stats.pixels == 600
    assert stats.scanlines == 30


def test_rectangle_spans_one_per_row():
    fb = Framebuffer(64, 64)
    s = rasterize(Polygon.rectangle(5, 5, 10, 10), fb)
    assert s.spans == 10 and s.edges == 2   # 2 horizontal edges skipped


@pytest.mark.parametrize("fn", [rasterize, rasterize_vectorized])
def test_partially_offscreen_is_clipped(fn):
    fb = Framebuffer(50, 50)
    s = fn(Polygon.rectangle(-20, -10, 40, 30, BLUE), fb)
    expected = np.zeros((50, 50), bool)
    expected[0:20, 0:20] = True
    assert np.array_equal(fb.mask_of(BLUE), expected)
    assert s.pixels == 400


def test_fully_offscreen_draws_nothing():
    fb = Framebuffer(50, 50)
    assert rasterize(Polygon.rectangle(100, 100, 10, 10), fb).pixels == 0
    assert rasterize_vectorized(Polygon.rectangle(-100, 5, 10, 10), fb).pixels == 0


def test_clip_option_gives_same_pixels():
    poly = Polygon.rectangle(-20, -10, 40, 30, BLUE).rotate(17)
    a, b = Framebuffer(50, 50), Framebuffer(50, 50)
    rasterize(poly, a)
    rasterize(poly, b, clip=True)
    diff = np.logical_xor(a.mask_of(BLUE), b.mask_of(BLUE)).sum()
    assert diff <= 2   # clipped vertices are recomputed in floating point
