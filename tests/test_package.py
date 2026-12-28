"""What people use after `pip install`: the command and the Python function."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import app
from app import cli
from app.processing import video
from app.motion.flow import FlowInterpolator

ROOT = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=2", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@needs_ffmpeg
def test_command_makes_a_video(clip, tmp_path, capsys):
    assert cli.main([str(clip), str(tmp_path / "out.mp4"), "--factor", "3", "--workers", "2"]) == 0
    assert "10 to 30 fps" in capsys.readouterr().out
    assert video.probe(str(tmp_path / "out.mp4")).frames == 19 * 3 + 1


@needs_ffmpeg
def test_python_function_and_progress(clip, tmp_path):
    seen = []
    app.interpolate(clip, tmp_path / "out.mp4", factor=2, workers=2, progress=seen.append)
    assert video.probe(str(tmp_path / "out.mp4")).fps == "20/1"
    assert seen[-1] == 1.0


@pytest.mark.parametrize("wrong", [{"factor": 9}, {"factor": 1}, {"mode": "magic"}, {"preprocess": "magic"}])
def test_python_function_refuses_wrong_options(wrong):
    with pytest.raises(ValueError):
        app.interpolate("in.mp4", "out.mp4", **wrong)


@needs_ffmpeg
def test_it_never_replaces_the_original(clip, capsys):
    before = clip.read_bytes()
    assert cli.main([str(clip), str(clip)]) == 1
    assert clip.read_bytes() == before and "another name" in capsys.readouterr().err


def test_missing_ffmpeg_says_how_to_install_it(monkeypatch, capsys):
    monkeypatch.setattr(video.shutil, "which", lambda _name: None)
    assert cli.main(["in.mp4", "out.mp4"]) == 1
    assert "Install it with" in capsys.readouterr().err


def test_read_only_frames_give_the_same_result():
    a, b = np.random.default_rng(1).integers(0, 255, (2, 64, 96, 3), dtype=np.uint8)
    locked = [frame.copy() for frame in (a, b)]
    for frame in locked:
        frame.flags.writeable = False
    assert np.array_equal(FlowInterpolator().between(a, b, 2)[0], FlowInterpolator().between(*locked, 2)[0])


def test_the_engine_needs_nothing_from_the_other_repositories():
    """It has to work alone. No address of another Tweenly service, no database, no account."""
    for path in (ROOT / "app").rglob("*.py"):
        text = path.read_text("utf-8")
        for word in ("http://job-service", "http://media-service", "psycopg", "urllib.request", "tweenly.jianofreo.com"):
            assert word not in text, f"{path.name} contains {word}"
    done = subprocess.run([sys.executable, "-c", "import app, app.api.server; print(app.__version__)"], cwd=ROOT, capture_output=True, text=True)
    assert done.stdout.strip() == app.__version__
