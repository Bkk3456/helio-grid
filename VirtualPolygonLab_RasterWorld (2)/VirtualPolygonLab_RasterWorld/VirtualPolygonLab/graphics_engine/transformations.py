"""2D geometric transformations using 3x3 homogeneous matrices.

A point (x, y) is written as the column vector [x, y, 1]^T, so a matrix M
transforms it as M @ p. Note: because screen y points DOWN, a positive
rotation angle appears CLOCKWISE on screen.
"""
from __future__ import annotations

import math

import numpy as np


def identity() -> np.ndarray:
    return np.eye(3)


def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx],
                     [0.0, 1.0, ty],
                     [0.0, 0.0, 1.0]])


def _about(m: np.ndarray, center: tuple[float, float] | None) -> np.ndarray:
    """Apply m about a reference point: T(c) @ m @ T(-c)."""
    if center is None:
        return m
    cx, cy = center
    return translation(cx, cy) @ m @ translation(-cx, -cy)


def rotation(angle_deg: float, center: tuple[float, float] | None = None) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    m = np.array([[c, -s, 0.0],
                  [s, c, 0.0],
                  [0.0, 0.0, 1.0]])
    return _about(m, center)


def scaling(sx: float, sy: float | None = None,
            center: tuple[float, float] | None = None) -> np.ndarray:
    if sy is None:
        sy = sx
    m = np.array([[sx, 0.0, 0.0],
                  [0.0, sy, 0.0],
                  [0.0, 0.0, 1.0]])
    return _about(m, center)


def compose(*matrices: np.ndarray) -> np.ndarray:
    """Combine transforms in the order they are APPLIED.

    compose(A, B, C) applies A first, then B, then C  ->  C @ B @ A.
    """
    result = identity()
    for m in matrices:
        result = m @ result
    return result


def apply(matrix: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Transform an (N, 2) vertex array, returning a new (N, 2) array."""
    v = np.asarray(vertices, dtype=np.float64)
    homo = np.hstack([v, np.ones((len(v), 1))])
    out = homo @ matrix.T
    return out[:, :2] / out[:, 2:3]
