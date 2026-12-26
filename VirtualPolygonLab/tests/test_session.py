import numpy as np

from graphics_engine import Framebuffer, Polygon, render_scene
from graphics_engine.session import RasterSession, render_instant


def polys():
    return [Polygon.triangle((5, 5), (40, 8), (20, 40), (255, 0, 0)),
            Polygon.star(60, 30, 25, 10, color=(0, 255, 0))]


def test_session_steps_match_full_render():
    fb_ref = Framebuffer(96, 64)
    render_scene(polys(), fb_ref)
    fb = Framebuffer(96, 64)
    s = RasterSession(polys(), fb)
    events = []
    while (ev := s.step()) is not None:
        events.append(ev)
    assert s.done and np.array_equal(fb.pixels, fb_ref.pixels)
    assert [e.first_row for e in events].count(True) == 2
    assert events[0].polygon_index == 0 and events[-1].polygon_index == 1
    ys = [e.step.y for e in events if e.polygon_index == 0]
    assert ys == sorted(ys)
    assert s.pixels_done == sum(e.step.pixels for e in events)


def test_finish_polygon_then_continue():
    fb = Framebuffer(96, 64)
    s = RasterSession(polys(), fb)
    s.step()
    s.finish_polygon()
    assert fb.count((255, 0, 0)) > 0 and fb.count((0, 255, 0)) <= 1 * 96
    s.run_to_end()
    assert s.done


def test_empty_and_offscreen():
    fb = Framebuffer(20, 20)
    assert RasterSession([], fb).step() is None
    s = RasterSession([Polygon.rectangle(100, 100, 5, 5)], fb)
    assert s.step() is None and s.done


def test_get_info():
    s = RasterSession([Polygon.rectangle(2, 3, 10, 6)], Framebuffer(20, 20))
    ev = s.step()
    assert ev.get_info.edges == 2 and ev.get_info.y_first == 3 and ev.get_info.y_last == 9


def test_render_instant_equals_session():
    a, b = Framebuffer(96, 64), Framebuffer(96, 64)
    render_instant(polys(), a)
    RasterSession(polys(), b).run_to_end()
    assert np.array_equal(a.pixels, b.pixels)


def test_deferred_fill_and_progress():
    fb = Framebuffer(96, 64)
    s = RasterSession(polys(), fb)
    assert s.total_rows > 0 and s.progress == 0
    ev = s.step(fill=False)
    assert fb.count((255, 0, 0)) == 0 and s.pixels_done == 0
    n = s.fill(ev)
    assert n == ev.step.pixels and s.pixels_done == n
    while (ev := s.step(fill=False)) is not None:
        s.fill(ev)
    ref = Framebuffer(96, 64)
    render_scene(polys(), ref)
    assert np.array_equal(fb.pixels, ref.pixels)
    assert s.rows_done == s.total_rows and s.progress == 1.0
