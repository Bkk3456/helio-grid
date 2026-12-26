import numpy as np

from graphics_engine import (ActiveEdgeTable, Framebuffer, GlobalEdgeTable, Polygon,
                             build_edges, clip_vertices, compute_spans, pair_intersections,
                             scanline_steps, span_to_pixels)


def test_build_edges_skips_horizontal():
    edges = build_edges(Polygon.rectangle(0, 0, 10, 10).vertices)
    assert len(edges) == 2
    assert all(e.inv_slope == 0 for e in edges)


def test_get_buckets_and_range():
    get = GlobalEdgeTable(build_edges(Polygon.triangle((200, 100), (100, 300), (300, 300)).vertices))
    assert get.y_min == 100 and get.y_max == 300
    assert len(get.edges_starting_at(100)) == 2
    xs = [e.x_start for e in get.edges_starting_at(100)]
    assert xs == sorted(xs)
    assert np.allclose([e.inv_slope for e in get.edges_starting_at(100)], [-0.5, 0.5])


def test_aet_lifecycle():
    get = GlobalEdgeTable(build_edges(Polygon.triangle((10, 0), (0, 10), (20, 10)).vertices))
    aet = ActiveEdgeTable()
    aet.add(get.edges_starting_at(0))
    aet.sort()
    x0 = aet.intersections()
    aet.advance()
    x1 = aet.intersections()
    assert x1[0] < x0[0] and x1[1] > x0[1]      # edges spread apart going down
    assert aet.remove_finished(10) == 2 and len(aet) == 0


def test_pairing_and_spans():
    assert pair_intersections([7.0, 1.0, 5.0, 3.0]) == [(1.0, 3.0), (5.0, 7.0)]
    assert span_to_pixels(2.5, 6.5) == (2, 6)
    assert span_to_pixels(2.6, 2.9) is None              # no pixel centre inside
    assert compute_spans([-5.0, 3.0, 8.0, 100.0], width=20) == [(0, 3), (8, 20)]


def test_steps_report_added_removed():
    steps = list(scanline_steps(Polygon.triangle((10, 0), (0, 10), (20, 10)), 30, 30))
    assert steps[0].added == 2 and steps[0].removed == 0
    assert all(len(s.intersections) % 2 == 0 for s in steps)
    assert sum(s.pixels for s in steps) > 0


def test_clip_vertices_inside_unchanged_and_outside_empty():
    sq = Polygon.rectangle(10, 10, 5, 5).vertices
    assert np.allclose(clip_vertices(sq, 0, 0, 100, 100), sq)
    assert len(clip_vertices(sq, 50, 50, 100, 100)) == 0


def test_clip_vertices_cuts_corner():
    out = clip_vertices(Polygon.rectangle(-10, -10, 20, 20).vertices, 0, 0, 100, 100)
    assert np.allclose(sorted(map(tuple, out)), sorted([(0, 0), (10, 0), (10, 10), (0, 10)]))


def test_framebuffer_png_roundtrip_header(tmp_path):
    fb = Framebuffer(4, 3, (1, 2, 3))
    p = fb.save_png(tmp_path / "x.png", scale=2)
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(data[16:20], "big") == 8 and int.from_bytes(data[20:24], "big") == 6


def test_fill_span_clips():
    fb = Framebuffer(10, 10)
    assert fb.fill_span(3, -5, 4, (9, 9, 9)) == 4
    assert fb.fill_span(3, 8, 50, (9, 9, 9)) == 2
    assert fb.fill_span(-1, 0, 5, (9, 9, 9)) == 0
