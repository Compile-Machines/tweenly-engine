"""A whole video on this computer: probe it, process its chunks side by side, join them and put the sound back.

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
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from .flow import warm_up
from .pipeline import Cancelled
from .worker import ChunkProcess

CHUNK_SECONDS = 2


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
                  workers: int | None = None, chunk_frames: int | None = None,
                  progress: Callable[[float], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> None:
    """Writes the finished video to `output`. Progress goes from 0 to 1. Raises VideoError or Cancelled."""
    source, output = os.path.abspath(source), os.path.abspath(output)
    if source == output:
        raise VideoError("Choose another name for the output, or it would replace the original")
    if mode != "blend":
        warm_up()  # otherwise every chunk would compile the same math at the same time
    workers = workers or default_workers()
    # Short videos are cut smaller, so every worker has something to do. Below 8 frames, starting up costs more than it saves
    size = chunk_frames or max(2, min(round(float(Fraction(info.fps)) * CHUNK_SECONDS), max(8, -(-info.frames // workers))))
    starts = range(0, info.frames, size)
    done_frames = [0] * len(starts)
    running: set[ChunkProcess] = set()
    lock = threading.Lock()
    failed = threading.Event()
    stopping = lambda: failed.is_set() or (should_stop is not None and should_stop())  # noqa: E731

    def run_chunk(index: int, workdir: str) -> str | None:
        if stopping():
            raise Cancelled()
        start = starts[index]
        chunk = ChunkProcess({
            "jobId": 0, "chunkIndex": index, "sourcePath": source, "startFrame": start,
            "frameCount": min(size, info.frames - start), "last": index == len(starts) - 1, "factor": factor, "mode": mode,
            "fps": info.fps, "width": info.width, "height": info.height, "preprocess": preprocess,
            "outputPath": os.path.join(workdir, f"chunk_{index:05d}.mp4"),
        }, {"ENGINE_THREADS": os.getenv("ENGINE_THREADS") or "2"})
        with lock:
            running.add(chunk)
        try:
            for event in chunk.events():
                if event["event"] == "progress":
                    done_frames[index] = event["framesDone"]
                    if progress is not None:
                        progress(min(1.0, sum(done_frames) / info.frames))
                    if stopping():
                        chunk.stop()
                elif event["event"] == "done":
                    return event["outputPath"]  # None: the frame count was an estimate and this part is empty
                elif event["event"] == "cancelled" or stopping():
                    raise Cancelled()
                else:
                    raise VideoError(event.get("message") or "The video could not be processed")
        except BaseException:
            failed.set()
            with lock:
                for other in running:
                    other.stop()
            raise
        finally:
            with lock:
                running.discard(chunk)

    with tempfile.TemporaryDirectory(prefix="tweenly-", dir=os.path.dirname(output)) as workdir:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_chunk, index, workdir) for index in range(len(starts))]
        errors = [error for future in futures if (error := future.exception()) is not None]
        if errors:  # the real cause, not the chunks that were stopped because of it
            raise next((error for error in errors if not isinstance(error, Cancelled)), errors[0])
        _join([path for future in futures if (path := future.result())], source, info.has_audio, workdir, output)


def _join(chunks: list[str], source: str, has_audio: bool, workdir: str, output: str) -> None:
    """Same as media-service: the picture is copied as is, the sound becomes AAC so it always fits in an MP4."""
    if not chunks:
        raise VideoError("No frames could be read from this video")
    names = os.path.join(workdir, "chunks.txt")
    with open(names, "w", encoding="utf-8") as fh:
        fh.writelines(f"file '{os.path.basename(path)}'\n" for path in chunks)
    joined = os.path.join(workdir, "joined.mp4")
    sound = ["-i", source, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"] if has_audio else ["-map", "0:v:0"]
    _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", names, *sound,
          "-c:v", "copy", "-movflags", "+faststart", joined])
    os.replace(joined, output)
