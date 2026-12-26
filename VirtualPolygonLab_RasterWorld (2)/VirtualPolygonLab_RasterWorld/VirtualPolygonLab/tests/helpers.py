"""Shared test helpers: an independent brute-force reference filler."""
import numpy as np

from graphics_engine import Framebuffer, Polygon


def reference_mask(poly: Polygon, width: int, height: int) -> np.ndarray:
    """Even-odd point-in-polygon test at every pixel centre (no edge tables).

    Uses the same half-open rule (y_low <= py < y_high, px < x_cross)
    so results should match the scan-line fill exactly.
    """
    px = np.arange(width) + 0.5
    py = np.arange(height)[:, None] + 0.5
    inside = np.zeros((height, width), dtype=bool)
    v = poly.vertices
    for i in range(len(v)):
        (xa, ya), (xb, yb) = v[i], v[(i + 1) % len(v)]
        if ya == yb:
            continue
        if ya > yb:
            xa, ya, xb, yb = xb, yb, xa, ya
        rows = (py >= ya) & (py < yb)                     # (H, 1)
        xc = xa + (py - ya) * (xb - xa) / (yb - ya)       # (H, 1)
        inside ^= rows & (px >= xc)                       # crossing to the left of the centre
    return inside


def filled_mask(fb: Framebuffer, color) -> np.ndarray:
    return fb.mask_of(color)
