"""Everything we compare. Each one gets N + 1 frames and gives back the N frames in between."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from app import config
from app.motion.flow import create_interpolator


def tweenly(frames: list[np.ndarray], mode: str = "flow", device: str = "cpu") -> list[np.ndarray]:
    engine = create_interpolator(mode, config.FLOW_MAX_SIDE, config.FLOW_PRESET, config.SCENE_CUT_THRESHOLD, device)
    return [engine.between(a, b, 2)[0] for a, b in zip(frames, frames[1:])]


def tweenly_gpu(frames: list[np.ndarray]) -> list[np.ndarray]:
    return tweenly(frames, device="gpu")


def crossfade(frames: list[np.ndarray]) -> list[np.ndarray]:
    return tweenly(frames, "blend")


def _write(frames: list[np.ndarray], *args: str) -> bytes:
    h, w = frames[0].shape[:2]
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "pipe:0", *args],
                          input=b"".join(f.tobytes() for f in frames), capture_output=True, check=True).stdout


def ffmpeg(frames: list[np.ndarray]) -> list[np.ndarray]:
    """FFmpeg's own motion interpolation, with its best settings."""
    h, w = frames[0].shape[:2]
    # It holds back the last frames, so the last one is repeated.
    raw = _write([*frames, frames[-1], frames[-1], frames[-1]],
                 "-vf", "minterpolate=fps=50:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1")
    out = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    # Whatever it leaves out at the start, a frame that was given has to come back where we expect it.
    distance = [float(np.abs(out[i].astype(np.int16) - frames[1]).mean()) for i in range(4)]
    second = int(np.argmin(distance))
    if second % 2 == 1 and distance[second] > 2:
        raise RuntimeError("minterpolate moved the frames")
    first_middle = second - 1
    middles = [out[first_middle + 2 * i] if first_middle + 2 * i >= 0 else None for i in range(len(frames) - 1)]
    if middles[0] is None:
        raise RuntimeError("minterpolate left out the first new frame")
    return middles


def rife(frames: list[np.ndarray], gpu: int = 0) -> list[np.ndarray]:
    """RIFE 4.6, a trained model, from https://github.com/nihui/rife-ncnn-vulkan (release 20221029).
    RIFE_DIR is the folder of the program."""
    home = Path(os.environ["RIFE_DIR"]).resolve()
    program = next(p for p in (home / "rife-ncnn-vulkan.exe", home / "rife-ncnn-vulkan") if p.exists())
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        given, made = Path(tmp) / "in", Path(tmp) / "out"
        given.mkdir(), made.mkdir()
        _write(frames, "-compression_level", "1", str(given / "%08d.png"))
        subprocess.run([str(program), "-i", str(given), "-o", str(made), "-m", str(home / "rife-v4.6"), "-g", str(gpu)], capture_output=True, check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(made / "%08d.png"), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                             capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)[1:2 * len(frames) - 2:2])


METHODS = {"tweenly": tweenly, "tweenly-gpu": tweenly_gpu, "crossfade": crossfade, "ffmpeg": ffmpeg, "rife": rife}
