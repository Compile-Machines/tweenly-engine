"""Dense optical flow: block-matching start + coarse-to-fine, robust, iterative Lucas-Kanade.

Brightness constancy says a pixel keeps its value as it moves:  I1(x + u) = I0(x).
Linearising around the current estimate u gives, for the correction du:

    Ix·du_x + Iy·du_y + It = 0          (It = I1(x + u) - I0(x))

One equation, two unknowns, so Lucas-Kanade assumes du is constant in a small window W around x
and solves the weighted least-squares system

    | Σw·Ix·Ix + λ   Σw·Ix·Iy     | |du_x|     | -Σw·Ix·It |
    | Σw·Ix·Iy       Σw·Iy·Iy + λ | |du_y|  =  | -Σw·Iy·It |

for EVERY pixel at once (each Σ is a box filter over W).
  - λ is a small Tikhonov term: in flat areas, where the system is singular, it makes du ≈ 0, so the
    flow inherited from the coarser level survives.
  - w = 1 / sqrt(1 + (It/σ)²) is a Charbonnier (robust) weight: pixels that don't fit the current
    motion at all, typically the far side of a motion boundary, get little say in the solution.

Three extra steps make it work on real footage, not just textbook images:
  1. Block matching at the coarsest level. Lucas-Kanade only sees motion of about a pixel or two, so
     the pyramid starts from an exhaustive integer search. That costs almost nothing on a tiny image
     and extends the capture range to search_radius · 2^levels pixels at full size.
  2. Candidate selection. After upsampling and after each refinement, every pixel keeps whichever
     candidate flow (new, previous, or zero) has the lowest patch matching cost. A static background
     next to a fast object can't inherit the object's motion this way.
  3. Propagation (as in PatchMatch): each pixel also tries its neighbours' flow vectors, so good
     estimates spread into regions where the local solve went wrong (frame borders, motion edges).
  4. A 3x3 median after each level removes isolated outliers, and a Gaussian smooths the field.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.engine.compiled import compiled, inlined
from app.engine.image import gradients
from app.engine.pyramid import box_filter, gaussian_blur
from app.engine.warp import bilinear, upscale_flow


@dataclass(frozen=True)
class FlowSettings:
    iterations: int = 4          # warp/solve rounds per pyramid level
    window_radius: int = 3       # LK window is (2r+1)^2 pixels
    regularization: float = 1.0  # λ, in (intensity units)^2
    robust_sigma: float = 10.0   # σ of the Charbonnier weight, in intensity units (0 = plain LK)
    max_step: float = 2.0        # largest correction per iteration (px); linearisation breaks beyond that
    search_radius: int = 4       # block-matching search at the coarsest level: ±r px there
    motion_penalty: float = 0.05 # tie-breaker in block matching: prefer smaller motion when costs are equal
    median: bool = True          # 3x3 median after each level
    smooth_sigma: float = 1.5    # Gaussian smoothing of the flow after each level (0 = off)
    finest_sigma: float = 3.5    # the same, on the last level. More would smear small fast objects on the levels before
    propagation: tuple[int, ...] = (8, 4, 2)  # PatchMatch-style neighbour distances per level (() = off)


# Same preset names the engine has always accepted through FLOW_PRESET.
PRESETS: dict[str, FlowSettings] = {
    "ultrafast": FlowSettings(iterations=1, median=False, search_radius=3, propagation=()),
    "fast": FlowSettings(iterations=2, propagation=(4,)),
    "medium": FlowSettings(iterations=4),
}


# ---- helpers ------------------------------------------------------------------------------

@inlined
def _sort2(a, b):
    return min(a, b), max(a, b)


@compiled
def _median3(field, out):
    """Median of 9 with 19 compare-exchanges (the classic network from Paeth, Graphics Gems, 1990): after these
    swaps, element 4 holds the median, without sorting and without branches."""
    h, w, channels = field.shape
    for y in range(h):
        up, row, down = field[max(y - 1, 0)], field[y], field[min(y + 1, h - 1)]
        for x in range(w):
            left, right = max(x - 1, 0), min(x + 1, w - 1)
            for c in range(channels):
                v0, v1, v2 = up[left, c], up[x, c], up[right, c]
                v3, v4, v5 = row[left, c], row[x, c], row[right, c]
                v6, v7, v8 = down[left, c], down[x, c], down[right, c]
                v1, v2 = _sort2(v1, v2)
                v4, v5 = _sort2(v4, v5)
                v7, v8 = _sort2(v7, v8)
                v0, v1 = _sort2(v0, v1)
                v3, v4 = _sort2(v3, v4)
                v6, v7 = _sort2(v6, v7)
                v1, v2 = _sort2(v1, v2)
                v4, v5 = _sort2(v4, v5)
                v7, v8 = _sort2(v7, v8)
                v3 = max(v0, v3)
                v5 = min(v5, v8)
                v4, v7 = _sort2(v4, v7)
                v6 = max(v3, v6)
                v4 = max(v1, v4)
                v2 = min(v2, v5)
                v4 = min(v4, v7)
                v4, v2 = _sort2(v4, v2)
                v4 = max(v6, v4)
                v4 = min(v4, v2)
                out[y, x, c] = v4


def median3(field: np.ndarray) -> np.ndarray:
    """3x3 median of each channel of an (H, W, C) field, edges replicated."""
    out = np.empty_like(field)
    _median3(field, out)
    return out


@compiled
def _warp_difference(i0, i1, flow, dx, dy, out):
    """|I1(x + flow(x + d)) - I0(x)| for every pixel x: how wrong the flow of the pixel at x + d is, used at x."""
    h, w = i0.shape
    for y in range(h):
        fy = min(max(y + dy, 0), h - 1)
        for x in range(w):
            fx = min(max(x + dx, 0), w - 1)
            value = bilinear(i1, np.float32(x) + flow[fy, fx, 0], np.float32(y) + flow[fy, fx, 1])
            out[y, x] = abs(value - i0[y, x])


def patch_cost(i0: np.ndarray, i1: np.ndarray, flow: np.ndarray, window_radius: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    """Mean absolute difference between I0's patch at x and I1's patch at x + flow(x + (dx, dy))."""
    difference = np.empty_like(i0)
    _warp_difference(i0, i1, flow, dx, dy, difference)
    return box_filter(difference, window_radius)


@compiled
def keep_better(flow, cost, candidate, candidate_cost, dx, dy):
    h, w = cost.shape
    for y in range(h):
        fy = min(max(y + dy, 0), h - 1)
        for x in range(w):
            if candidate_cost[y, x] < cost[y, x]:
                fx = min(max(x + dx, 0), w - 1)
                cost[y, x] = candidate_cost[y, x]
                flow[y, x, 0] = candidate[fy, fx, 0]
                flow[y, x, 1] = candidate[fy, fx, 1]


def pick_best(i0: np.ndarray, i1: np.ndarray, window_radius: int, best: np.ndarray,
              best_cost: np.ndarray | None, *candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, keep `best` unless a candidate has a strictly lower patch cost.
    Returns (flow, cost); pass the cost back in next time so it isn't recomputed."""
    flow = best.copy()
    cost = patch_cost(i0, i1, best, window_radius) if best_cost is None else best_cost.copy()
    for candidate in candidates:
        keep_better(flow, cost, candidate, patch_cost(i0, i1, candidate, window_radius), 0, 0)
    return flow, cost


def propagate(i0: np.ndarray, i1: np.ndarray, flow: np.ndarray, cost: np.ndarray,
              window_radius: int, distances: tuple[int, ...]) -> np.ndarray:
    """PatchMatch-style propagation: every pixel also tries the flow of the pixels `d` away to the
    left, right, above and below, and keeps whichever matches best. Good flow spreads into areas
    where the estimate went wrong (borders, motion boundaries, textureless patches)."""
    cost = cost.copy()
    for d in distances:
        before, flow = flow, flow.copy()
        for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
            keep_better(flow, cost, before, patch_cost(i0, i1, before, window_radius, dx, dy), dx, dy)
    return flow


@compiled
def _shift_difference(i0, i1, dx, dy, out):
    h, w = i0.shape
    for y in range(h):
        row = i1[min(max(y + dy, 0), h - 1)]
        for x in range(w):
            out[y, x] = abs(row[min(max(x + dx, 0), w - 1)] - i0[y, x])


def block_match(i0: np.ndarray, i1: np.ndarray, radius: int, window_radius: int,
                motion_penalty: float) -> np.ndarray:
    """Exhaustive integer search: for every pixel, the shift in [-r, r]^2 with the lowest patch cost."""
    best_cost = np.full(i0.shape, np.inf, dtype=np.float32)
    best = np.zeros((*i0.shape, 2), dtype=np.float32)
    difference = np.empty_like(i0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            _shift_difference(i0, i1, dx, dy, difference)
            cost = box_filter(difference, window_radius)
            cost += np.float32(motion_penalty * np.hypot(dx, dy))
            better = cost < best_cost
            best_cost[better] = cost[better]
            best[better] = (dx, dy)
    return best


# ---- Lucas-Kanade -------------------------------------------------------------------------

@compiled
def _products(i0, gx0, gy0, second, flow, robust_sigma, out):
    """The five products of the 2x2 system for every pixel, before they are averaged over the window.
    `second` holds I1 and its gradients side by side, so one look-up reads all three."""
    h, w = i0.shape
    one, half = np.float32(1), np.float32(0.5)
    robust = one / (robust_sigma * robust_sigma) if robust_sigma > 0 else np.float32(0)
    for y in range(h):
        for x in range(w):
            tx, ty = np.float32(x) + flow[y, x, 0], np.float32(y) + flow[y, x, 1]
            # Matches that land outside the frame read edge pixels: they carry no information.
            if not (tx >= 0 and tx <= w - 1 and ty >= 0 and ty <= h - 1):
                for c in range(5):
                    out[y, x, c] = np.float32(0)
                continue
            x0, y0 = int(tx), int(ty)
            x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
            wx, wy = tx - np.float32(x0), ty - np.float32(y0)
            w11 = wx * wy
            w01, w10 = wx - w11, wy - w11
            w00 = one - wx - w10
            a, b, c_, d = second[y0, x0], second[y0, x1], second[y1, x0], second[y1, x1]
            it = a[0] * w00 + b[0] * w01 + c_[0] * w10 + d[0] * w11 - i0[y, x]
            # Averaging both frames' gradients (the second one warped into place) is more accurate
            # than using I0's alone when the motion isn't tiny.
            ix = half * (gx0[y, x] + a[1] * w00 + b[1] * w01 + c_[1] * w10 + d[1] * w11)
            iy = half * (gy0[y, x] + a[2] * w00 + b[2] * w01 + c_[2] * w10 + d[2] * w11)
            weight = one / np.sqrt(one + it * it * robust)
            wix, wiy = weight * ix, weight * iy
            out[y, x, 0] = wix * ix
            out[y, x, 1] = wiy * iy
            out[y, x, 2] = wix * iy
            out[y, x, 3] = wix * it
            out[y, x, 4] = wiy * it


@compiled
def _solve(sums, regularization, max_step, flow):
    """Solves the 2x2 system of every pixel and moves the flow, at most max_step pixels."""
    one = np.float32(1)
    for y in range(flow.shape[0]):
        for x in range(flow.shape[1]):
            sxx, syy = sums[y, x, 0] + regularization, sums[y, x, 1] + regularization
            sxy, bx, by = sums[y, x, 2], -sums[y, x, 3], -sums[y, x, 4]
            inverse = one / (sxx * syy - sxy * sxy)  # never 0: the regularization makes the matrix positive definite
            du = (syy * bx - sxy * by) * inverse
            dv = (sxx * by - sxy * bx) * inverse
            limit = min(one, max_step / max(np.sqrt(du * du + dv * dv), np.float32(1e-6)))
            flow[y, x, 0] += du * limit
            flow[y, x, 1] += dv * limit


def lucas_kanade_level(i0: np.ndarray, i1: np.ndarray, flow: np.ndarray, s: FlowSettings) -> np.ndarray:
    """Refine `flow` (I0 → I1) at one pyramid level. Returns a new array."""
    gx0, gy0 = gradients(i0)
    second = np.stack([i1, *gradients(i1)], axis=2)
    products = np.empty((*i0.shape, 5), np.float32)
    flow = flow.copy()
    for _ in range(s.iterations):
        _products(i0, gx0, gy0, second, flow, np.float32(s.robust_sigma), products)
        _solve(box_filter(products, s.window_radius), np.float32(s.regularization), np.float32(s.max_step), flow)
    return flow


def estimate_flow(pyr0: list[np.ndarray], pyr1: list[np.ndarray], settings: FlowSettings,
                  finest_level: int = 0) -> np.ndarray:
    """Flow I0 → I1 at pyramid level `finest_level`, solved coarse-to-fine from the top of the pyramid.

    Stopping at a finest_level > 0 is how the engine keeps cost down on big frames: motion is
    estimated on a small copy and upscaled afterwards (see warp.upscale_flow).
    """
    if len(pyr0) != len(pyr1):
        raise ValueError("pyramids must have the same number of levels")
    s = settings
    coarsest = len(pyr0) - 1
    flow: np.ndarray | None = None

    for level in range(coarsest, finest_level - 1, -1):
        i0, i1 = pyr0[level], pyr1[level]
        h, w = i0.shape
        zero = np.zeros((h, w, 2), dtype=np.float32)

        if flow is None:
            start = block_match(i0, i1, s.search_radius, s.window_radius, s.motion_penalty)
            start_cost = None
        else:
            start, start_cost = pick_best(i0, i1, s.window_radius, upscale_flow(flow, h, w, 2), None, zero)

        refined = lucas_kanade_level(i0, i1, start, s)
        if s.median:
            refined = median3(refined)
        refined = gaussian_blur(refined, s.finest_sigma if level == finest_level else s.smooth_sigma)
        # Refinement can drift where there is no texture or across motion boundaries: keep what matches.
        flow, cost = pick_best(i0, i1, s.window_radius, start, start_cost, refined)
        # Propagation on the coarse levels only: that's where a bad estimate spreads widest, and the
        # images are small there. At the finest level Lucas-Kanade's own correction is enough.
        if s.propagation and level > finest_level:
            flow = propagate(i0, i1, flow, cost, s.window_radius, s.propagation)
    return flow
