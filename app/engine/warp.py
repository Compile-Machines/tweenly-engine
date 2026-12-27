"""Bilinear sampling: our own version of OpenCV's remap.

    out(x, y) = img(map_x(x, y), map_y(x, y))

Coordinates outside the image are clamped to the nearest edge pixel (BORDER_REPLICATE).
"""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled, inlined


@inlined
def bilinear(img, x, y):
    """The value of a (H, W) image between its pixels: the four neighbours, weighted by how close they are."""
    h, w = img.shape
    x = min(max(x, np.float32(0)), np.float32(w - 1))
    y = min(max(y, np.float32(0)), np.float32(h - 1))
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    wx, wy = x - np.float32(x0), y - np.float32(y0)
    top = img[y0, x0] + wx * (img[y0, x1] - np.float32(img[y0, x0]))
    bottom = img[y1, x0] + wx * (img[y1, x1] - np.float32(img[y1, x0]))
    return top + wy * (bottom - top)


@compiled
def _remap(img, map_x, map_y, out):
    h, w = img.shape[:2]
    for y in range(map_x.shape[0]):
        for x in range(map_x.shape[1]):
            sx = min(max(map_x[y, x], np.float32(0)), np.float32(w - 1))
            sy = min(max(map_y[y, x], np.float32(0)), np.float32(h - 1))
            x0, y0 = int(sx), int(sy)
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            wx, wy = sx - np.float32(x0), sy - np.float32(y0)
            w11 = wx * wy
            w01, w10 = wx - w11, wy - w11
            w00 = np.float32(1) - wx - w10
            for c in range(img.shape[2]):
                out[y, x, c] = img[y0, x0, c] * w00 + img[y0, x1, c] * w01 + img[y1, x0, c] * w10 + img[y1, x1, c] * w11


def remap(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    img = np.ascontiguousarray(img, np.float32)
    stacked = img if img.ndim == 3 else img[..., None]
    out = np.empty((*map_x.shape, stacked.shape[2]), np.float32)
    _remap(stacked, np.ascontiguousarray(map_x, np.float32), np.ascontiguousarray(map_y, np.float32), out)
    return out if img.ndim == 3 else out[..., 0]


def warp_by_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """out(x) = img(x + flow(x)). Backward warping: pulls pixels from img along the flow."""
    ys, xs = np.mgrid[0:flow.shape[0], 0:flow.shape[1]].astype(np.float32)
    return remap(img, xs + flow[..., 0], ys + flow[..., 1])


@compiled
def _upscale(img, scale, gain, out):
    h, w, channels = img.shape
    inv = np.float32(1.0 / scale)
    for y in range(out.shape[0]):
        sy = min(np.float32(y) * inv, np.float32(h - 1))
        y0 = int(sy)
        y1, wy = min(y0 + 1, h - 1), sy - np.float32(y0)
        for x in range(out.shape[1]):
            sx = min(np.float32(x) * inv, np.float32(w - 1))
            x0 = int(sx)
            x1, wx = min(x0 + 1, w - 1), sx - np.float32(x0)
            for c in range(channels):
                top = img[y0, x0, c] + wx * (img[y0, x1, c] - img[y0, x0, c])
                bottom = img[y1, x0, c] + wx * (img[y1, x1, c] - img[y1, x0, c])
                out[y, x, c] = gain * (top + wy * (bottom - top))


def upscale(img: np.ndarray, out_h: int, out_w: int, scale: int, gain: float = 1.0) -> np.ndarray:
    """Resize a pyramid level back up by `scale` (a power of two): pixel x up here ↔ x / scale down there."""
    if scale == 1 and img.shape[:2] == (out_h, out_w):
        return img
    stacked = img if img.ndim == 3 else img[..., None]
    out = np.empty((out_h, out_w, stacked.shape[2]), np.float32)
    _upscale(np.ascontiguousarray(stacked), scale, np.float32(gain), out)
    return out if img.ndim == 3 else out[..., 0]


def upscale_flow(flow: np.ndarray, out_h: int, out_w: int, scale: int) -> np.ndarray:
    """Resize the field AND scale the vectors: 3 px of motion at half size is 6 px at full size."""
    return upscale(flow, out_h, out_w, scale, gain=scale)
