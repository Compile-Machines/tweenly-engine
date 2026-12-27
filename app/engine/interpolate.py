"""Building the in-between frame at time t (0 < t < 1), given the flows from that frame back to
each real frame (from project.py: F_t→0 = -t·u_t, F_t→1 = (1-t)·u_t).

Both frames are pulled to time t and blended, weighting each by how close it is in time and
whether the content is visible in it:

    w0 = (1-t)·(1 - H0)          H0: "this pixel's content is hidden in frame 0"
    w1 =   t  ·(1 - H1)          H1: "this pixel's content is hidden in frame 1"
    I_t = (w0·warp(I_0, F_t→0) + w1·warp(I_1, F_t→1)) / (w0 + w1)

H1 comes from frame 0's occlusion mask (frame-0 pixels covered in frame 1) sampled along F_t→0,
and H0 from frame 1's mask sampled along F_t→1. Content hidden in one frame must come from the
other, so the hidden frame's weight drops.

Moving objects are drawn once, at their in-between position, instead of the two faint copies a
plain cross-fade gives.
"""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled, inlined
from app.engine.warp import bilinear

# Keeps the division safe and falls back to a plain time-weighted blend where both masks say "hidden".
_EPS = np.float32(1e-3)


@inlined
def _flow_at(flow, x, y, inverse):
    """The motion at a full-size pixel, read from the smaller flow field (bilinear)."""
    h, w = flow.shape[:2]
    sx, sy = min(np.float32(x) * inverse, np.float32(w - 1)), min(np.float32(y) * inverse, np.float32(h - 1))
    x0, y0 = int(sx), int(sy)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    wx, wy = sx - np.float32(x0), sy - np.float32(y0)
    w11 = wx * wy
    w01, w10 = wx - w11, wy - w11
    w00 = np.float32(1) - wx - w10
    return (flow[y0, x0, 0] * w00 + flow[y0, x1, 0] * w01 + flow[y1, x0, 0] * w10 + flow[y1, x1, 0] * w11,
            flow[y0, x0, 1] * w00 + flow[y0, x1, 1] * w01 + flow[y1, x0, 1] * w10 + flow[y1, x1, 1] * w11)


@inlined
def _cubic(f):
    """Catmull-Rom weights of the four pixels around a position. Bilinear sampling would blur the picture a little."""
    half = np.float32(0.5)
    f2 = f * f
    f3 = f2 * f
    return (half * (-f3 + np.float32(2) * f2 - f), half * (np.float32(3) * f3 - np.float32(5) * f2 + np.float32(2)),
            half * (np.float32(-3) * f3 + np.float32(4) * f2 + f), half * (f3 - f2))


@inlined
def _sample(frame, x, y, out):
    """The colour of a uint8 (H, W, 3) frame between its pixels."""
    h, w = frame.shape[:2]
    x, y = min(max(x, np.float32(0)), np.float32(w - 1)), min(max(y, np.float32(0)), np.float32(h - 1))
    x0, y0 = int(x), int(y)
    cx, cy = _cubic(x - np.float32(x0)), _cubic(y - np.float32(y0))
    c0, c1, c2 = np.float32(0), np.float32(0), np.float32(0)
    xa, xb, xc, xd = max(x0 - 1, 0), x0, min(x0 + 1, w - 1), min(x0 + 2, w - 1)
    for j in range(4):
        row = frame[min(max(y0 + j - 1, 0), h - 1)]
        wy = cy[j]
        c0 += wy * (cx[0] * row[xa, 0] + cx[1] * row[xb, 0] + cx[2] * row[xc, 0] + cx[3] * row[xd, 0])
        c1 += wy * (cx[0] * row[xa, 1] + cx[1] * row[xb, 1] + cx[2] * row[xc, 1] + cx[3] * row[xd, 1])
        c2 += wy * (cx[0] * row[xa, 2] + cx[1] * row[xb, 2] + cx[2] * row[xc, 2] + cx[3] * row[xd, 2])
    out[0], out[1], out[2] = c0, c1, c2


@compiled
def _synthesize(frame0, frame1, motion, occ0, occ1, scale, t, out):
    h, w = frame0.shape[:2]
    a, b = np.empty(3, np.float32), np.empty(3, np.float32)
    one = np.float32(1)
    inverse = one / np.float32(scale)
    s = one - t
    for y in range(h):
        for x in range(w):
            u, v = _flow_at(motion, x, y, inverse)
            u, v = u * scale, v * scale
            ax, ay = np.float32(x) - t * u, np.float32(y) - t * v
            bx, by = np.float32(x) + s * u, np.float32(y) + s * v
            hidden_in_1 = bilinear(occ0, ax * inverse, ay * inverse)  # the frame-0 source of this pixel is covered in frame 1
            hidden_in_0 = bilinear(occ1, bx * inverse, by * inverse)  # the frame-1 source of this pixel is covered in frame 0
            w0 = s * (one - hidden_in_0 + _EPS)
            w1 = t * (one - hidden_in_1 + _EPS)
            w0 = w0 / (w0 + w1)
            w1 = one - w0
            _sample(frame0, ax, ay, a)
            _sample(frame1, bx, by, b)
            for c in range(3):
                out[y, x, c] = np.uint8(min(max(a[c] * w0 + b[c] * w1, np.float32(0)), np.float32(255)) + np.float32(0.5))


def synthesize(frame0: np.ndarray, frame1: np.ndarray, motion: np.ndarray, occ0: np.ndarray, occ1: np.ndarray,
               scale: int, t: float) -> np.ndarray:
    """The frames are full size (H, W, C); the motion u_t and the masks can be `scale` times smaller.
    Returns the in-between frame as uint8 (H, W, C), ready for the encoder."""
    out = np.empty_like(frame0)
    _synthesize(frame0, frame1, motion, occ0, occ1, np.float32(scale), np.float32(t), out)
    return out
