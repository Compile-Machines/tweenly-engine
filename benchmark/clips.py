"""The test clips. Only free ones: "no restrictions", public domain or CC BY. They are downloaded when needed, and only
the few seconds that are used, so nothing of them is stored in this repository.

The Xiph files are raw video, where every frame has the same size: frame N can be fetched without the rest.
"""
from __future__ import annotations

import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

XIPH = "https://media.xiph.org/video/derf/y4m/"
FRAMES = 21  # 10 of them are hidden and remade
WIDTH = 1280


@dataclass(frozen=True)
class Clip:
    name: str
    url: str
    start: float  # frame number for Xiph, seconds for the others
    what: str
    credit: str


_SVT = "SVT Sveriges Television AB, no restrictions"
_TUM = "Taurus Media Technik, no restrictions"
_TOS = "(CC) Blender Foundation, mango.blender.org, CC BY 3.0"

CLIPS = [
    Clip("parkrun", XIPH + "720p50_parkrun_ter.y4m", 220, "man running, camera follows, fine branches", _SVT),
    Clip("stockholm", XIPH + "720p5994_stockholm_ter.y4m", 300, "slow pan over a city", _SVT),
    Clip("shields", XIPH + "720p50_shields_ter.y4m", 200, "man walking past a detailed wall", _SVT),
    Clip("mobcal", XIPH + "720p50_mobcal_ter.y4m", 250, "toy train and a moving calendar", _SVT),
    Clip("pedestrians", XIPH + "pedestrian_area_1080p25.y4m", 200, "people passing very close to the camera", _TUM),
    Clip("tractor", XIPH + "tractor_1080p25.y4m", 300, "tractor in a field, camera follows", _TUM),
    Clip("rush_hour", XIPH + "rush_hour_1080p25.y4m", 250, "slow traffic", _TUM),
    Clip("station", XIPH + "station2_1080p25.y4m", 150, "slow zoom out over railway tracks", _TUM),
    Clip("blue_sky", XIPH + "blue_sky_1080p25.y4m", 120, "turning camera, leaves against the sky", _TUM),
    Clip("riverbed", XIPH + "riverbed_1080p25.y4m", 120, "running water, almost impossible to follow", _TUM),
    Clip("meeting", XIPH + "vidyo1_720p_60fps.y4m", 300, "people talking at a table", "Vidyo, public domain"),
    Clip("steel_walk", "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov", 170.0, "film scene, camera moves sideways", _TOS),
    Clip("steel_face", "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov", 390.6, "film scene, face and robot arm", _TOS),
    Clip("steel_action", "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov", 480.5, "film scene, very fast motion", _TOS),
]


def _get(url: str, first: int, last: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _xiph(clip: Clip) -> bytes:
    """The file header plus the frames that are used: together they are a valid, short file."""
    header = _get(clip.url, 0, 199).split(b"\n", 1)[0] + b"\n"
    fields = {part[:1]: part[1:] for part in header.decode("ascii").split()[1:]}
    frame = len(b"FRAME\n") + int(fields["W"]) * int(fields["H"]) * 3 // 2  # they are all 4:2:0
    first = len(header) + int(clip.start) * frame
    data = _get(clip.url, first, first + FRAMES * frame - 1)
    if len(data) != FRAMES * frame or not data.startswith(b"FRAME\n"):
        raise RuntimeError(f"{clip.name}: the file on the server has changed")
    return header + data


def fetch(clip: Clip, folder: Path) -> Path:
    path = folder / f"{clip.name}_{clip.start:g}.mkv"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    raw = _xiph(clip) if clip.url.startswith(XIPH) else None
    source = ["-i", "pipe:0"] if raw else ["-ss", f"{clip.start}", "-i", clip.url]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *source, "-map", "0:v:0", "-frames:v", str(FRAMES), "-vf", f"scale={WIDTH}:-2:flags=lanczos",
                    "-pix_fmt", "yuv420p", "-c:v", "ffv1", "-f", "matroska", str(part)], input=raw, check=True)
    part.replace(path)
    return path


def fetch_all(clips: list[Clip], folder: Path) -> list[Path]:
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(lambda clip: fetch(clip, folder), clips))


def read(path: Path) -> list[np.ndarray]:
    """All frames as uint8 BGR."""
    size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True, check=True).stdout.strip().split(",")
    w, h = int(size[0]), int(size[1])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"], capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))
