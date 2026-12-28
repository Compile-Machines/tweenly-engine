"""A whole video on this computer: probe it, make the frames in between, and put the sound back.

In the Tweenly cloud, job-service and media-service do these steps. This is the same thing in one place, for the
command line and the local API.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from .pipeline import Cancelled
from .worker import ChunkProcess


class VideoError(Exception):
    """Something is wrong with the video itself. The text is safe to show."""


@dataclass(frozen=True)
class VideoInfo:
    fps: str
    width: int
    height: int
    frames: int
    duration: float
    has_audio: bool


def default_workers() -> int:
    return int(os.getenv("ENGINE_WORKERS") or max(1, (os.cpu_count() or 2) // 2))


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    how = {"win32": "winget install Gyan.FFmpeg", "darwin": "brew install ffmpeg"}.get(sys.platform, "sudo apt install ffmpeg")
    raise VideoError(f"FFmpeg is missing. Install it with:  {how}\nThen open a new terminal and try again. Other ways: https://ffmpeg.org/download.html")


def _run(args: list[str]) -> str:
    done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0:
        lines = done.stderr.strip().splitlines()
        raise VideoError(f"{args[0]} failed: {lines[-1] if lines else done.returncode}")
    return done.stdout


def _rate(value: str | None) -> Fraction:
    try:
        return Fraction(value or "0")
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def probe(path: str) -> VideoInfo:
    require_ffmpeg()
    if not os.path.isfile(path):
        raise VideoError(f"There is no file {path}")
    try:
        info = json.loads(_run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]))
    except VideoError:
        raise VideoError("This file is not a readable video") from None
    streams = info.get("streams", [])
    # A cover picture inside an audio file also counts as "video" for ffprobe
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise VideoError("This file has no video in it")
    fps = next((rate for rate in (_rate(video.get("avg_frame_rate")), _rate(video.get("r_frame_rate"))) if 0 < rate <= 240), None)
    if fps is None:
        raise VideoError("Could not read the frame rate of this video")

    width, height = int(video["width"]), int(video["height"])
    # Phones store portrait video sideways plus a rotation, and ffmpeg turns it while decoding
    rotation = next((s["rotation"] for s in video.get("side_data_list", []) if "rotation" in s), video.get("tags", {}).get("rotate", 0))
    if abs(int(float(rotation))) % 180 == 90:
        width, height = height, width

    duration = float(video.get("duration") or info.get("format", {}).get("duration") or 0)
    frames = int(video.get("nb_frames") or 0) or round(duration * float(fps))
    if frames < 2:
        raise VideoError("A video needs at least two frames")
    return VideoInfo(f"{fps.numerator}/{fps.denominator}", width, height, frames, duration or frames / float(fps),
                     any(s.get("codec_type") == "audio" for s in streams))


def process_video(source: str, output: str, info: VideoInfo, factor: int, mode: str = "flow", preprocess: str = "",
                  workers: int | None = None, device: str | None = None, progress: Callable[[float], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> None:
    """Writes the finished video to `output`. Progress goes from 0 to 1. Raises VideoError or Cancelled."""
    source, output = os.path.abspath(source), os.path.abspath(output)
    if source == output:
        raise VideoError("Choose another name for the output, or it would replace the original")
    stopping = lambda: should_stop is not None and should_stop()  # noqa: E731
    if stopping():
        raise Cancelled()

    with tempfile.TemporaryDirectory(prefix="tweenly-", dir=os.path.dirname(output)) as workdir:
        # The whole video is one chunk here: one reader and one encoder, with many frames calculated in between
        chunk = ChunkProcess({
            "jobId": 0, "chunkIndex": 0, "sourcePath": source, "startFrame": 0, "frameCount": info.frames, "last": True,
            "factor": factor, "mode": mode, "fps": info.fps, "width": info.width, "height": info.height,
            "preprocess": preprocess, "outputPath": os.path.join(workdir, "picture.mp4"),
        }, {"ENGINE_WORKERS": str(workers or default_workers()), "ENGINE_THREADS": os.getenv("ENGINE_THREADS") or "0",
            **({"ENGINE_DEVICE": device} if device else {})})
        try:
            for event in chunk.events():
                if event["event"] == "progress":
                    if progress is not None:
                        progress(min(1.0, event["framesDone"] / info.frames))
                    if stopping():
                        chunk.stop()
                elif event["event"] == "done":
                    if event["outputPath"] is None:
                        raise VideoError("No frames could be read from this video")
                    if stopping():
                        raise Cancelled()
                    _add_sound(event["outputPath"], source, info.has_audio, workdir, output)
                elif event["event"] == "cancelled" or stopping():
                    raise Cancelled()
                else:
                    raise VideoError(event.get("message") or "The video could not be processed")
        finally:
            chunk.stop()
            chunk.wait()


def _add_sound(picture: str, source: str, has_audio: bool, workdir: str, output: str) -> None:
    """Same as media-service: the picture is copied as is, the sound becomes AAC so it always fits in an MP4."""
    finished = os.path.join(workdir, "finished.mp4")
    sound = ["-i", source, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"] if has_audio else ["-map", "0:v:0"]
    _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", picture, *sound, "-c:v", "copy", "-movflags", "+faststart", finished])
    os.replace(finished, output)
