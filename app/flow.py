"""Frame interpolators: given frames A and B, produce the (factor - 1) frames in between.

This module is the interface the pipeline uses. The math is in native/src and is all hand-written, in Rust (no OpenCV,
no learned models):

    1. brightness + Gaussian pyramid of both frames, and a scene-cut check      image.rs
    2. block matching + coarse-to-fine Lucas-Kanade, A to B and B to A          flow.rs
       (solved on a copy whose longest side is <= max_side)
    3. what is hidden in the other frame                                        between.rs
    4. for each new frame: move the motion to its time, then draw it from       between.rs
       both frames at full size

The motion is worked out ONCE per pair; every in-between frame reuses it.

A frame is a uint8 array: blue, green, red (H, W, 3), or how videos are stored, yuv420p (H * 3/2, W): the brightness
of every pixel, then two colours for every 2x2 pixels. The second one is half the data, so it is faster.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from . import _native


class Interpolator(Protocol):
    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        ...


class BlendInterpolator:
    """Plain cross-fade. Fastest, but moving objects ghost. Kept as the 'blend' mode."""

    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        a, b = a.astype(np.uint16), b.astype(np.uint16)
        return [((a * (factor - step) + b * step + factor // 2) // factor).astype(np.uint8) for step in range(1, factor)]


class FlowInterpolator:
    """Bidirectional optical-flow interpolation. Use one per thread."""

    def __init__(self, max_side: int = 640, preset: str = "medium", scene_cut_threshold: float = 40.0) -> None:
        self._engine = _native.Engine(max_side, preset, scene_cut_threshold)
        self._last: np.ndarray | None = None  # frame B of one pair is frame A of the next: it is only read once

    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        if a is not self._last:
            self._load(a)
        self._load(b)
        self._last = b
        times = [step / factor for step in range(1, factor)]
        if not self._engine.compare():
            # Scene cut: nothing connects these frames. Repeat the nearest real one instead of inventing garbage.
            return [a if t < 0.5 else b for t in times]
        frames = []
        for t in times:
            frame = np.empty(a.shape, np.uint8)
            self._engine.draw(t, frame)
            frames.append(frame)
        return frames

    def _load(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        packed = frame.ndim == 3
        self._engine.load(np.ascontiguousarray(frame), w, h if packed else h * 2 // 3, "bgr24" if packed else "yuv420p")


def create_interpolator(mode: str, max_side: int, preset: str, scene_cut_threshold: float) -> Interpolator:
    if mode == "blend":
        return BlendInterpolator()
    return FlowInterpolator(max_side=max_side, preset=preset, scene_cut_threshold=scene_cut_threshold)
