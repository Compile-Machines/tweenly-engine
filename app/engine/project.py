"""Flow projection: where is every pixel at time t, and how is it moving? (Baker et al., 2011)

Reading F_0→1 at the in-between pixel's own position (the Super SloMo "linear" shortcut) breaks when
a small object moves further than its own width: at that position F_0→1 and F_1→0 describe
DIFFERENT things (the object in one frame, background in the other). Super SloMo fixes that with a
learned network. We fix it geometrically instead, by forward-splatting the flow:

    every pixel x of frame 0 lands at  x + t·F_0→1(x)       carrying motion  u = F_0→1(x)
    every pixel y of frame 1 lands at  y + (1-t)·F_1→0(y)   carrying motion  u = -F_1→0(y)

which gives u_t, the 0→1 motion of whatever sits at each pixel at time t. Then:

    F_t→0 = -t·u_t        F_t→1 = (1-t)·u_t

Collisions (two sources landing on one pixel) are resolved z-buffer style, lowest key wins:

    key = photometric error of the source  +  penalty · occluded(source)  -  κ · |u - global motion|

  - a source whose flow doesn't match (high error, or occluded in the other frame) loses;
  - between equally good sources, the one moving AGAINST the camera/global motion is treated as the
    foreground object in front. That's right for a static camera (the moving thing is in front) and
    for a panning one (the tracked subject is in front).

Pixels nothing lands on (holes) are filled from their neighbours.
"""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled
from app.engine.flow import patch_cost
from app.engine.pyramid import gaussian_blur

OCCLUSION_PENALTY = 50.0  # intensity units: an occluded source almost always loses
FOREGROUND_BONUS = 0.25   # κ, intensity units per pixel of motion away from the global motion
_FILL_ITERATIONS = 64
SMOOTH_SIGMA = 1.5        # landing on whole pixels leaves small steps in the motion; without this, edges look torn


def photometric_error(i0: np.ndarray, i1: np.ndarray, f01: np.ndarray) -> np.ndarray:
    """|I1(x + F01(x)) - I0(x)| averaged over a 3x3 window: how well each pixel's flow fits."""
    return patch_cost(i0, i1, f01, 1)


def global_motion(f01: np.ndarray) -> np.ndarray:
    """Dominant (camera) motion: per-component median of the flow field."""
    return np.median(f01.reshape(-1, 2), axis=0).astype(np.float32)


def splat_key(error: np.ndarray, occluded: np.ndarray, motion: np.ndarray, background: np.ndarray) -> np.ndarray:
    deviation = np.hypot(motion[..., 0] - background[0], motion[..., 1] - background[1])
    return (error + OCCLUSION_PENALTY * occluded - FOREGROUND_BONUS * deviation).astype(np.float32)


@compiled
def _splat(flow, key, time, sign, best, out):
    """Each source lands on the pixel nearest its sub-pixel target (the small gaps this leaves are
    filled afterwards). Z-buffer: the smallest key per target pixel wins."""
    h, w = key.shape
    for y in range(h):
        for x in range(w):
            u, v = flow[y, x, 0], flow[y, x, 1]
            tx, ty = int(np.rint(np.float32(x) + time * u)), int(np.rint(np.float32(y) + time * v))
            if tx >= 0 and tx < w and ty >= 0 and ty < h and key[y, x] < best[ty, tx]:
                best[ty, tx] = key[y, x]
                out[ty, tx, 0] = sign * u
                out[ty, tx, 1] = sign * v


@compiled
def _fill_holes(field, best, background):
    """Grow the known values into the holes, one ring of pixels per round (average of the known neighbours)."""
    h, w = best.shape
    empty = np.float32(np.inf)
    holes = np.empty((h * w, 2), np.int32)
    count = 0
    for y in range(h):
        for x in range(w):
            if best[y, x] == empty:
                holes[count, 0], holes[count, 1] = y, x
                count += 1
    values = np.empty((count, 2), np.float32)
    ready = np.empty(count, np.bool_)
    for _ in range(_FILL_ITERATIONS):
        if count == 0:
            return
        for i in range(count):
            y, x = holes[i, 0], holes[i, 1]
            total_u, total_v, known = np.float32(0), np.float32(0), 0
            for ny in range(max(y - 1, 0), min(y + 2, h)):
                for nx in range(max(x - 1, 0), min(x + 2, w)):
                    if best[ny, nx] != empty:
                        total_u += field[ny, nx, 0]
                        total_v += field[ny, nx, 1]
                        known += 1
            ready[i] = known > 0
            if known > 0:
                values[i, 0], values[i, 1] = total_u / np.float32(known), total_v / np.float32(known)
        left = 0
        for i in range(count):
            y, x = holes[i, 0], holes[i, 1]
            if ready[i]:
                field[y, x, 0], field[y, x, 1] = values[i, 0], values[i, 1]
                best[y, x] = np.float32(0)
            else:
                holes[left, 0], holes[left, 1] = y, x
                left += 1
        if left == count:
            break
        count = left
    for i in range(count):
        field[holes[i, 0], holes[i, 1], 0] = background[0]
        field[holes[i, 0], holes[i, 1], 1] = background[1]


def project_flow(f01: np.ndarray, f10: np.ndarray, key0: np.ndarray, key1: np.ndarray,
                 background: np.ndarray, t: float) -> np.ndarray:
    """u_t: the frame-0 → frame-1 motion of the content at each pixel at time t. (H, W, 2) float32.

    key0 / key1 are the splat keys of frame 0's and frame 1's pixels (see splat_key), computed once
    per frame pair because they don't depend on t.
    """
    best = np.full(key0.shape, np.inf, np.float32)
    motion = np.zeros_like(f01)
    _splat(f01, key0, np.float32(t), np.float32(1), best, motion)
    _splat(f10, key1, np.float32(1.0 - t), np.float32(-1), best, motion)
    _fill_holes(motion, best, background)
    return gaussian_blur(motion, SMOOTH_SIGMA)
