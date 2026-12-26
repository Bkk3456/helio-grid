"""Framebuffer module: an (H, W, 3) uint8 NumPy array plus PNG/PPM export.

PNG writing uses only zlib + struct, so no image library is required.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

Color = tuple[int, int, int]


class Framebuffer:
    def __init__(self, width: int = 800, height: int = 600, background: Color = (0, 0, 0)):
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.width = int(width)
        self.height = int(height)
        self.background: Color = tuple(background)
        self.pixels = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Z-buffer stores 1/z (0 = infinitely far, larger = nearer); used by 3D faces only
        self.depth = np.zeros((self.height, self.width), dtype=np.float64)
        self.clear()

    # ---------- drawing primitives ----------
    def clear(self, color: Color | None = None) -> None:
        self.pixels[:, :] = color if color is not None else self.background
        self.depth[:, :] = 0.0

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def set_pixel(self, x: int, y: int, color: Color) -> None:
        if self.in_bounds(x, y):
            self.pixels[y, x] = color

    def get_pixel(self, x: int, y: int) -> Color:
        return tuple(int(c) for c in self.pixels[y, x])

    def fill_span(self, y: int, x_start: int, x_end: int, color: Color) -> int:
        """Fill pixels [x_start, x_end) on row y with one vectorized slice write.

        Returns the number of pixels written (after clipping to the buffer).
        """
        if not 0 <= y < self.height:
            return 0
        x0 = max(0, x_start)
        x1 = min(self.width, x_end)
        if x0 >= x1:
            return 0
        self.pixels[y, x0:x1] = color
        return x1 - x0

    def fill_span_depth(self, y: int, x_start: int, x_end: int, color: Color,
                        plane: tuple[float, float, float]) -> int:
        """Like fill_span, but each pixel passes a Z-buffer test first.

        plane gives 1/z = a*px + b*py + c at pixel centres; a pixel is written
        only if it is nearer (larger 1/z) than what the Z-buffer already holds.
        Returns the number of pixels actually written.
        """
        if not 0 <= y < self.height:
            return 0
        x0 = max(0, x_start)
        x1 = min(self.width, x_end)
        if x0 >= x1:
            return 0
        a, b, c = plane
        inv_z = a * (np.arange(x0, x1) + 0.5) + (b * (y + 0.5) + c)
        row = self.depth[y, x0:x1]
        nearer = inv_z > row
        row[nearer] = inv_z[nearer]
        self.pixels[y, x0:x1][nearer] = color
        return int(nearer.sum())

    def depth_image(self) -> np.ndarray:
        """Z-buffer as a grey (H, W, 3) image: near = bright, empty = black."""
        d = self.depth
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        filled = d > 0
        if filled.any():
            lo, hi = d[filled].min(), d[filled].max()
            t = (d - lo) / (hi - lo) if hi > lo else np.ones_like(d)
            g = (60 + 195 * t).astype(np.uint8)
            img[filled] = np.repeat(g[filled][:, None], 3, axis=1)
        return img

    # ---------- queries ----------
    def mask_of(self, color: Color) -> np.ndarray:
        """Boolean (H, W) mask of pixels that exactly equal `color`."""
        return np.all(self.pixels == np.asarray(color, dtype=np.uint8), axis=2)

    def count(self, color: Color) -> int:
        return int(self.mask_of(color).sum())

    def copy(self) -> "Framebuffer":
        fb = Framebuffer(self.width, self.height, self.background)
        fb.pixels[:] = self.pixels
        fb.depth[:] = self.depth
        return fb

    # ---------- export ----------
    def scaled(self, factor: int) -> np.ndarray:
        """Nearest-neighbour upscale (handy for viewing small buffers)."""
        if factor <= 1:
            return self.pixels
        return np.repeat(np.repeat(self.pixels, factor, axis=0), factor, axis=1)

    def save_png(self, path: str | Path, scale: int = 1) -> Path:
        img = self.scaled(scale)
        h, w, _ = img.shape
        raw = b"".join(b"\x00" + img[row].tobytes() for row in range(h))

        def chunk(tag: bytes, data: bytes) -> bytes:
            body = tag + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 6))
               + chunk(b"IEND", b""))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path

    def save_ppm(self, path: str | Path, scale: int = 1) -> Path:
        img = self.scaled(scale)
        h, w, _ = img.shape
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"P6\n{w} {h}\n255\n".encode() + img.tobytes())
        return path

    def to_ascii(self, filled: str = "#", empty: str = ".") -> str:
        bg = self.mask_of(self.background)
        return "\n".join("".join(empty if b else filled for b in row) for row in bg)
