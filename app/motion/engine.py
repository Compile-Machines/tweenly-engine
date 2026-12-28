"""Single steps of the math in native/src, to test them or to play with them one by one.

`FlowInterpolator` in flow.py does everything in one go and doesn't go through here.

  - a picture is a float32 array (H, W) or (H, W, C); a colour frame is uint8 blue, green, red (H, W, 3)
  - a flow is float32 (H, W, 2): how far right and how far down every pixel moves, in pixels
"""
from __future__ import annotations

import numpy as np

from . import _native


def _floats(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, np.float32)


def _same_shape(step, array: np.ndarray, *options) -> np.ndarray:
    array = _floats(array)
    out = np.empty_like(array)
    step(array, *options, out)
    return out


def to_gray(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    out = np.empty((h, w), np.float32)
    _native.gray(np.ascontiguousarray(frame), w, h, "bgr24", out)
    return out


def gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = _floats(image)
    gx, gy = np.empty_like(image), np.empty_like(image)
    _native.gradients(image, gx, gy)
    return gx, gy


def gaussian_kernel(sigma: float) -> np.ndarray:
    return np.array(_native.gaussian_kernel(sigma), np.float32)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return _same_shape(_native.blur, image, sigma)


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    return _same_shape(_native.box_filter, image, radius)


def median3(image: np.ndarray) -> np.ndarray:
    return _same_shape(_native.median3, image)


def downsample(image: np.ndarray) -> np.ndarray:
    out = np.empty(((image.shape[0] + 1) // 2, (image.shape[1] + 1) // 2), np.float32)
    _native.downsample(_floats(image), out)
    return out


def warp_by_flow(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """out(x) = image(x + flow(x)), between pixels; the edges repeat outside the picture"""
    out = np.empty((*flow.shape[:2], *image.shape[2:]), np.float32)
    _native.warp(_floats(image), _floats(flow), out)
    return out


def double_flow(flow: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """The motion of a picture twice as big: twice the pixels, and twice the distance"""
    out = np.empty((out_h, out_w, 2), np.float32)
    _native.double(_floats(flow), out_w, out_h, out)
    return out


def estimate_flow(first: np.ndarray, second: np.ndarray, preset: str = "medium", level: int = 0) -> np.ndarray:
    """The motion from one brightness picture to another, at 1 / 2^level of their size"""
    h, w = first.shape
    out = np.empty((-(-h >> level), -(-w >> level), 2), np.float32)
    _native.estimate_flow(_floats(first), _floats(second), preset, level, out)
    return out


def occlusion_mask(f_ab: np.ndarray, f_ba: np.ndarray, soften_sigma: float = 1.0) -> np.ndarray:
    """1 where a pixel of A can't be seen in B, 0 where it can"""
    out = np.empty(f_ab.shape[:2], np.float32)
    _native.occlusion(_floats(f_ab), _floats(f_ba), soften_sigma, out)
    return out
