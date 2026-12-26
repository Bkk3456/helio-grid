"""Scan-Line module: pair intersections (even-odd rule) and convert to pixel spans.

A pixel x on the current row is filled when its centre x + 0.5 lies in
[x_left, x_right). So the span covers integer pixels
    ceil(x_left - 0.5) .. ceil(x_right - 0.5) - 1
"""
from __future__ import annotations

import math


def pair_intersections(xs: list[float]) -> list[tuple[float, float]]:
    """Sort intersections and pair them: (x0,x1), (x2,x3), ...  (even-odd rule)."""
    s = sorted(xs)
    return [(s[i], s[i + 1]) for i in range(0, len(s) - 1, 2)]


def span_to_pixels(x_left: float, x_right: float, width: int | None = None) -> tuple[int, int] | None:
    """Return the half-open pixel range [x_start, x_end), clipped to [0, width)."""
    x_start = math.ceil(x_left - 0.5)
    x_end = math.ceil(x_right - 0.5)
    if width is not None:
        x_start = max(0, x_start)
        x_end = min(width, x_end)
    if x_start >= x_end:
        return None
    return x_start, x_end


def compute_spans(xs: list[float], width: int | None = None) -> list[tuple[int, int]]:
    spans = []
    for xl, xr in pair_intersections(xs):
        s = span_to_pixels(xl, xr, width)
        if s is not None:
            spans.append(s)
    return spans
