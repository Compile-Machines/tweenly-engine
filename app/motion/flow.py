"""Frame interpolators: given frames A and B, produce the (factor - 1) frames in between.

This module is the interface the pipeline uses. The math is in native/src and is all hand-written, in Rust (no OpenCV,
no learned models):

    1. brightness + Gaussian pyramid of both frames, and a scene-cut check      image.rs
    2. block matching + coarse-to-fine Lucas-Kanade, A to B and B to A          flow.rs
       (solved on a copy whose longest side is <= max_side)
    3. what is hidden in the other frame                                        between.rs
    4. for each new frame: move the motion to its time, then draw it from       between.rs
       both frames at full size

gpu.rs and gpu.wgsl do the same steps on a graphics card.

The motion is worked out ONCE per pair; every in-between frame reuses it.

A frame is a uint8 array: blue, green, red (H, W, 3), or how videos are stored, yuv420p (H * 3/2, W): the brightness
of every pixel, then two colours for every 2x2 pixels. The second one is half the data, so it is faster.
"""
from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future
from typing import Protocol

import numpy as np

from . import _native


class Interpolator(Protocol):
    """Several threads can call the same one at the same time."""

    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        ...


class BlendInterpolator:
    """Plain cross-fade. Fastest, but moving objects ghost. Kept as the 'blend' mode."""

    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        a, b = a.astype(np.uint16), b.astype(np.uint16)
        return [((a * (factor - step) + b * step + factor // 2) // factor).astype(np.uint8) for step in range(1, factor)]


class CardFailed(Exception):
    """The graphics card stopped working, for example because its memory is full. The processor can still do it."""


class FlowInterpolator:
    """Bidirectional optical-flow interpolation. Many threads can use the same one."""

    def __init__(self, max_side: int = 640, preset: str = "medium", scene_cut_threshold: float = 40.0,
                 device: str = "cpu", workers: int = 1) -> None:
        """device: "cpu", "gpu", or "auto": a graphics card when there is a fast one. workers: how many threads use it."""
        self._engine = _native.Engine(max_side, preset, scene_cut_threshold, device)
        self.card: str | None = self._engine.card  # its name, or None on the processor
        # A few pairs keep a graphics card busy; more only use more of its memory
        self.workers = min(workers, 4) if self.card else workers
        # Frame B of one pair is frame A of the next, so the last few are kept and each is only prepared once.
        # Not more than needed: one 4K frame takes many megabytes.
        self._recent: deque[tuple[np.ndarray, Future]] = deque(maxlen=2 * self.workers + 2)
        self._lock = threading.Lock()

    def between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        try:
            return self._between(a, b, factor)
        except BaseException as exc:  # a Rust panic is not an Exception
            if self.card is None or isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise CardFailed(f"The graphics card ({self.card}) failed: {exc}") from exc

    def _between(self, a: np.ndarray, b: np.ndarray, factor: int) -> list[np.ndarray]:
        times = [step / factor for step in range(1, factor)]
        pair = self._engine.pair(self._frame(a), self._frame(b))
        if pair is None:
            # Scene cut: nothing connects these frames. Repeat the nearest real one instead of inventing garbage.
            return [a if t < 0.5 else b for t in times]
        frames = []
        for t in times:
            frame = np.empty(a.shape, np.uint8)
            pair.draw(t, frame)
            frames.append(frame)
        return frames

    def _frame(self, frame: np.ndarray):
        with self._lock:
            ready = next((ready for known, ready in self._recent if known is frame), None)
            if missing := ready is None:
                ready = Future()
                self._recent.append((frame, ready))
        if missing:
            h, w = frame.shape[:2]
            packed = frame.ndim == 3
            try:
                ready.set_result(self._engine.frame(np.ascontiguousarray(frame), w, h if packed else h * 2 // 3,
                                                    "bgr24" if packed else "yuv420p"))
            except BaseException as exc:
                ready.set_exception(exc)
        return ready.result()


def create_interpolator(mode: str, max_side: int, preset: str, scene_cut_threshold: float, device: str = "cpu",
                        workers: int = 1) -> Interpolator:
    if mode == "blend":
        return BlendInterpolator()
    return FlowInterpolator(max_side=max_side, preset=preset, scene_cut_threshold=scene_cut_threshold, device=device, workers=workers)
