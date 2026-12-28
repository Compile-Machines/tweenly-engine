"""Tweenly: more frames for any video, with hand-written math. No trained model and no account, and a
graphics card only makes it faster.

    import tweenly
    tweenly.interpolate("input.mp4", "output.mp4", factor=4)
"""
from __future__ import annotations

from typing import Callable

__version__ = "1.2.0"


def interpolate(source: str, output: str, factor: int = 2, mode: str = "flow", preprocess: str = "",
                workers: int | None = None, progress: Callable[[float], None] | None = None,
                device: str | None = None) -> None:
    """Writes `source` with `factor` (2 to 8) times the frames to `output`, an MP4 with the same sound.

    mode        "flow" follows the motion, "blend" is a fast cross-fade
    preprocess  "denoise", "deband", "sharpen", separated by commas
    workers     frames calculated at the same time (default: half the processor's cores)
    progress    called with a number from 0 to 1
    device      where the math runs: "cpu", "gpu", or "auto" (default): a graphics card if there is a fast one

    Raises ValueError for a wrong option, and tweenly.processing.video.VideoError when something is wrong with the video.
    """
    from .processing.ffmpeg_io import parse_preprocess
    from .processing.video import probe, process_video

    if factor not in range(2, 9):
        raise ValueError("factor must be from 2 to 8")
    if mode not in ("flow", "blend"):
        raise ValueError('mode must be "flow" or "blend"')
    if device not in (None, "auto", "cpu", "gpu"):
        raise ValueError('device must be "auto", "cpu" or "gpu"')
    parse_preprocess(preprocess)
    process_video(str(source), str(output), probe(str(source)), factor, mode, preprocess, workers, device, progress=progress)
