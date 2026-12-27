"""Basic per-pixel image operations."""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled


@compiled
def _gray(frame, out):
    # ITU-R BT.601 luma weights, in B, G, R order because ffmpeg hands us bgr24 frames.
    for y in range(frame.shape[0]):
        for x in range(frame.shape[1]):
            out[y, x] = (np.float32(0.114) * frame[y, x, 0] + np.float32(0.587) * frame[y, x, 1]
                         + np.float32(0.299) * frame[y, x, 2])


def to_gray(frame: np.ndarray) -> np.ndarray:
    """uint8 BGR (H, W, 3) → float32 luminance (H, W) in 0..255."""
    if frame.ndim == 2:
        return frame.astype(np.float32)
    out = np.empty(frame.shape[:2], np.float32)
    _gray(frame, out)
    return out


@compiled
def _gradients(img, gx, gy):
    h, w = img.shape
    half = np.float32(0.5)
    for y in range(h):
        up, down = img[max(y - 1, 0)], img[min(y + 1, h - 1)]
        row = img[y]
        for x in range(w):
            gy[y, x] = (down[x] - up[x]) * half
        for x in range(1, w - 1):
            gx[y, x] = (row[x + 1] - row[x - 1]) * half
        gx[y, 0] = (row[min(1, w - 1)] - row[0]) * half
        gx[y, w - 1] = (row[w - 1] - row[max(w - 2, 0)]) * half


def gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences dI/dx and dI/dy, edges replicated. Returns float32 (H, W) each."""
    img = np.ascontiguousarray(img, np.float32)
    gx, gy = np.empty_like(img), np.empty_like(img)
    _gradients(img, gx, gy)
    return gx, gy


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Round and clamp a float image to a contiguous uint8 image (what the encoder expects)."""
    return np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8))


def mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())
