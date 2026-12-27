"""Filters and the Gaussian image pyramid.

The pyramid lets optical flow handle large motion: 32 px of motion at full size is 2 px four levels
down, where Lucas-Kanade's small-motion assumption holds. Flow is solved at the coarsest level first,
then refined level by level (coarse-to-fine).

Level k has size ceil(size / 2^k), and pixel x at level k sits at pixel x * 2^k at level 0.
"""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled

# 5-tap binomial kernel ≈ Gaussian with sigma 1: the classic Burt & Adelson pyramid filter.
_BINOMIAL_5 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / np.float32(16.0)


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


@compiled
def convolve_rows(img, kernel, channels, step, out):
    """Separable convolution with replicated edges: down the columns, then along the row, one row at a time.

    `img` is (H, W * channels). `step` 2 keeps every second row and pixel (for the pyramid, one channel only).
    """
    h, n = img.shape
    size = len(kernel)
    r = size // 2
    pad = r * channels
    line = np.empty(n + 2 * pad, np.float32)
    full = np.empty(n, np.float32)
    for oy in range(out.shape[0]):
        y = oy * step
        middle = line[pad:pad + n]
        middle[:] = np.float32(0)
        for k in range(size):
            row = img[min(max(y + k - r, 0), h - 1)]
            weight = kernel[k]
            for x in range(n):
                middle[x] += weight * row[x]
        for x in range(pad):
            line[x] = line[pad + x % channels]
            line[pad + n + x] = line[pad + n - channels + x % channels]
        target = out[oy] if step == 1 else full
        target[:] = np.float32(0)
        for k in range(size):
            shifted = line[k * channels:k * channels + n]
            weight = kernel[k]
            for x in range(n):
                target[x] += weight * shifted[x]
        if step != 1:
            for x in range(out.shape[1]):
                out[oy, x] = full[x * step]


def convolve_separable(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Same 1-D kernel along rows then columns. Works on (H, W) and (H, W, C)."""
    img = np.ascontiguousarray(img, np.float32)
    channels = 1 if img.ndim == 2 else img.shape[2]
    out = np.empty_like(img)
    convolve_rows(img.reshape(len(img), -1), kernel, channels, 1, out.reshape(len(img), -1))
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return convolve_separable(img, gaussian_kernel(sigma))


def box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1) x (2r+1) window. Used as the Lucas-Kanade integration window."""
    size = 2 * radius + 1
    return convolve_separable(img, np.full(size, 1.0 / size, np.float32))


def downsample(img: np.ndarray) -> np.ndarray:
    """Blur (anti-alias) then keep every second pixel."""
    h, w = img.shape
    out = np.empty(((h + 1) // 2, (w + 1) // 2), np.float32)
    convolve_rows(img, _BINOMIAL_5, 1, 2, out)
    return out


def build_pyramid(img: np.ndarray, min_side: int = 12, max_levels: int = 12) -> list[np.ndarray]:
    """[level 0 (full size), level 1 (half), ...] until the next level would be smaller than min_side."""
    levels = [np.ascontiguousarray(img, np.float32)]
    while len(levels) < max_levels:
        h, w = levels[-1].shape[:2]
        if min((h + 1) // 2, (w + 1) // 2) < min_side:
            break
        levels.append(downsample(levels[-1]))
    return levels
