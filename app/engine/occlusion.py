"""Occlusion detection by forward-backward consistency (Sundaram, Brox & Keutzer, 2010).

If pixel x in A really moves to y = x + F_a→b(x) in B, then B's flow at y should point straight back:
F_b→a(y) ≈ -F_a→b(x). When it doesn't, x is covered up (occluded) in B, or the flow there is wrong;
either way B can't be trusted for that pixel.

    occluded  ⇔  |F_ab(x) + F_ba(y)|² > α·(|F_ab(x)|² + |F_ba(y)|²) + β

Pixels whose match lands outside the frame are occluded too (they leave the picture).
"""
from __future__ import annotations

import numpy as np

from app.engine.compiled import compiled
from app.engine.pyramid import gaussian_blur

ALPHA = np.float32(0.01)
BETA = np.float32(0.5)


@compiled
def _inconsistent(f_ab, f_ba, out):
    h, w = out.shape
    one = np.float32(1)
    for y in range(h):
        for x in range(w):
            u, v = f_ab[y, x, 0], f_ab[y, x, 1]
            tx, ty = np.float32(x) + u, np.float32(y) + v
            if not (tx >= 0 and tx <= w - 1 and ty >= 0 and ty <= h - 1):
                out[y, x] = one
                continue
            x0, y0 = int(tx), int(ty)
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            wx, wy = tx - np.float32(x0), ty - np.float32(y0)
            bu = (one - wy) * ((one - wx) * f_ba[y0, x0, 0] + wx * f_ba[y0, x1, 0]) + wy * ((one - wx) * f_ba[y1, x0, 0] + wx * f_ba[y1, x1, 0])
            bv = (one - wy) * ((one - wx) * f_ba[y0, x0, 1] + wx * f_ba[y0, x1, 1]) + wy * ((one - wx) * f_ba[y1, x0, 1] + wx * f_ba[y1, x1, 1])
            error = (u + bu) * (u + bu) + (v + bv) * (v + bv)
            out[y, x] = one if error > ALPHA * (u * u + v * v + bu * bu + bv * bv) + BETA else np.float32(0)


def occlusion_mask(f_ab: np.ndarray, f_ba: np.ndarray, soften_sigma: float = 1.0) -> np.ndarray:
    """Soft mask over A's pixels: 1.0 = not visible in B, 0.0 = visible. float32 (H, W)."""
    mask = np.empty(f_ab.shape[:2], np.float32)
    _inconsistent(f_ab, f_ba, mask)
    # Soft edges blend better than a hard cut-out.
    return np.clip(gaussian_blur(mask, soften_sigma), 0.0, 1.0)
