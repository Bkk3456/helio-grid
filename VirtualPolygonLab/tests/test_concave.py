import numpy as np
import pytest

from graphics_engine import Framebuffer, Polygon, rasterize, rasterize_vectorized
from helpers import reference_mask

C = (255, 100, 160)


def u_shape():
    return Polygon([(10, 10), (20, 10), (20, 40), (40, 40), (40, 10), (50, 10),
                    (50, 50), (10, 50)], C, "concave")


@pytest.mark.parametrize("fn", [rasterize, rasterize_vectorized])
def test_u_shape_notch_empty(fn):
    fb = Framebuffer(64, 64)
    fn(u_shape(), fb)
    mask = fb.mask_of(C)
    assert not mask[10:40, 20:40].any()          # notch stays empty
    assert mask[10:40, 10:20].all() and mask[10:40, 40:50].all()   # both arms
    assert mask[40:50, 10:50].all()              # base
    assert mask.sum() == 40 * 40 - 20 * 30


def test_u_shape_two_spans_in_arm_rows():
    from graphics_engine import scanline_steps
    steps = {s.y: s for s in scanline_steps(u_shape(), 64, 64)}
    assert steps[20].spans == [(10, 20), (40, 50)]
    assert steps[45].spans == [(10, 50)]
    assert len(steps[20].active_edges) == 4


@pytest.mark.parametrize("fn", [rasterize, rasterize_vectorized])
def test_star_matches_reference(fn):
    poly = Polygon.star(100, 100, 80, 32, points=7, color=C)
    fb = Framebuffer(200, 200)
    fn(poly, fb)
    assert not poly.is_convex()
    assert np.array_equal(fb.mask_of(C), reference_mask(poly, 200, 200))


def test_self_intersecting_even_odd():
    # pentagram drawn as one self-crossing loop -> centre pentagon is a hole
    poly = Polygon([(100, 10), (153, 172), (15, 72), (185, 72), (47, 172)], C)
    fb = Framebuffer(200, 200)
    rasterize(poly, fb)
    assert fb.get_pixel(100, 100) == (0, 0, 0)   # hole under even-odd rule
    assert fb.get_pixel(100, 30) == C            # a tip
    assert np.array_equal(fb.mask_of(C), reference_mask(poly, 200, 200))


@pytest.mark.parametrize("seed", range(25))
def test_random_polygons_scanline_equals_vectorized_and_reference(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 14))
    poly = Polygon(rng.uniform(-20, 140, size=(n, 2)), C)   # random, often self-crossing
    a, b = Framebuffer(120, 100), Framebuffer(120, 100)
    rasterize(poly, a)
    rasterize_vectorized(poly, b)
    assert np.array_equal(a.pixels, b.pixels)
    assert np.array_equal(a.mask_of(C), reference_mask(poly, 120, 100))
