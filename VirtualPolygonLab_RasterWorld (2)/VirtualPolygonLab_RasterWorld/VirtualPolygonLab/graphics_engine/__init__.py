"""CPU software rasterization engine (Phase 1 of Virtual Polygon Laboratory)."""
from . import transformations
from .clipping import clip_polygon, clip_vertices
from .edge_table import ActiveEdgeTable, Edge, GlobalEdgeTable, build_edges
from .framebuffer import Framebuffer
from .polygon import DepthPolygon, Polygon
from .rasterizer import (RasterStats, fill_polygon_span, ScanlineStep, rasterize, rasterize_vectorized,
                         render_scene, scanline_steps)
from .scanline import compute_spans, pair_intersections, span_to_pixels
from .session import RasterSession, render_instant
from .polygon_io import PolygonError, parse_vertices_text, polygon_from_spec, validate_vertices

__all__ = [
    "transformations", "clip_polygon", "clip_vertices", "ActiveEdgeTable", "Edge",
    "GlobalEdgeTable", "build_edges", "Framebuffer", "Polygon", "RasterStats",
    "ScanlineStep", "rasterize", "rasterize_vectorized", "render_scene", "scanline_steps",
    "compute_spans", "pair_intersections", "span_to_pixels", "RasterSession", "render_instant",
    "PolygonError", "parse_vertices_text", "polygon_from_spec", "validate_vertices",
    "DepthPolygon", "fill_polygon_span",
]
