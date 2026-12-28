"""The Rust part: every way of running it has to give the same frames."""
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from app.motion import _native
from app.motion.flow import CardFailed, FlowInterpolator
from app.processing.pipeline import interpolate_frames

ROOT = Path(__file__).resolve().parents[1]


def scene(shift, h=180, w=320):
    """A textured background moving slowly to the left, and a bright square moving `shift` to the right. The texture
    doesn't repeat: otherwise wrong motions would fit as well as the right one, and rounding would decide."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    background, rng = np.full((h, w), 95.0), np.random.default_rng(3)
    for _ in range(14):
        fx, fy = rng.uniform(-0.3, 0.3, 2)
        background += rng.uniform(4, 9) * np.sin(fx * (xs + shift / 5) + fy * ys + rng.uniform(0, 6))
    frame = np.repeat(background[..., None], 3, axis=2)
    frame[..., 1] += 15
    frame[70:110, 100 + shift:140 + shift] = 230
    return np.clip(frame, 0, 255).astype(np.uint8)


def to_yuv(frame):
    """yuv420p, only roughly: brightness is all the engine needs to find the motion"""
    y = (16 + frame.mean(axis=2) * 219 / 255).astype(np.uint8)
    h, w = y.shape
    return np.concatenate([y.ravel(), frame[::2, ::2, 0].ravel(), frame[1::2, 1::2, 2].ravel()]).reshape(h * 3 // 2, w)


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float64) - b) ** 2), 1e-9))


@pytest.fixture(scope="module")
def card():
    try:
        return FlowInterpolator(device="gpu")
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_processors_without_avx2_give_exactly_the_same_frames():
    code = """if 1:
        import hashlib
        from app.motion.flow import FlowInterpolator
        from tests.test_native import scene, to_yuv
        frames = FlowInterpolator(max_side=200).between(to_yuv(scene(0)), to_yuv(scene(30)), 3) + FlowInterpolator().between(scene(0), scene(30), 2)
        print(hashlib.md5(b"".join(f.tobytes() for f in frames)).hexdigest())"""
    seen = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, **extra}, capture_output=True, text=True, check=True).stdout
            for extra in ({}, {"TWEENLY_PLAIN": "1"})}
    assert len(seen) == 1


def test_video_frames_move_like_ordinary_ones():
    middle = FlowInterpolator().between(to_yuv(scene(0)), to_yuv(scene(30)), 2)[0]
    brightness, real = middle[:180], to_yuv(scene(15))[:180]
    assert middle.shape == (270, 320) and psnr(brightness, real) > 32
    columns = np.where((brightness > 200).any(axis=0))[0]
    assert abs((columns.min() + columns.max()) / 2 - 134.5) <= 2


def test_frames_that_do_not_move_stay_exactly_the_same():
    for frame in (scene(0), to_yuv(scene(0))):
        assert np.abs(FlowInterpolator().between(frame, frame.copy(), 2)[0].astype(int) - frame).max() == 0


@pytest.mark.parametrize("size", [(2, 2), (16, 2), (2, 40), (24, 24), (62, 34), (720, 50), (1000, 90)])
def test_unusual_sizes(size):
    w, h = size
    a, b = (np.random.default_rng(k).integers(80, 120, (h * 3 // 2, w), dtype=np.uint8) for k in (1, 2))
    assert FlowInterpolator(max_side=200).between(a, b, 2)[0].shape == a.shape
    a, b = (np.random.default_rng(k).integers(80, 120, (h - 1, w - 1, 3), dtype=np.uint8) for k in (1, 2))
    assert FlowInterpolator(max_side=200).between(a, b, 2)[0].shape == a.shape


def test_many_at_the_same_time_come_out_in_order_and_equal():
    frames = [to_yuv(scene(k * 4)) for k in range(12)]
    results = []
    for workers in (1, 5):
        out = []
        assert interpolate_frames(frames, len(frames), 3, FlowInterpolator(), out.append, workers=workers) == 12
        results.append(hashlib.md5(b"".join(f.tobytes() for f in out)).hexdigest())
    assert results[0] == results[1]


def test_wrong_input_is_refused():
    engine = _native.Engine(640, "medium", 40.0, "cpu")
    with pytest.raises(ValueError):
        engine.frame(np.zeros(100, np.uint8), 64, 64, "yuv420p")
    with pytest.raises(ValueError):
        engine.frame(np.zeros(3 * 3 * 3 // 2, np.uint8), 3, 3, "yuv420p")
    with pytest.raises(ValueError):
        _native.Engine(640, "medium", 40.0, "magic")
    a, b = (engine.frame(np.full((96, 64), 100, np.uint8), 64, 64, "yuv420p") for _ in "ab")
    with pytest.raises(ValueError):
        engine.pair(a, b).draw(0.5, np.zeros(10, np.uint8))


@pytest.mark.parametrize("make", [scene, lambda shift: to_yuv(scene(shift))])
def test_the_graphics_card_draws_the_same(card, make):
    a, b = make(0), make(30)
    for ours, theirs in zip(FlowInterpolator().between(a, b, 4), card.between(a, b, 4)):
        assert psnr(ours, theirs) > 36


@pytest.mark.parametrize("size", [(2, 2), (16, 2), (62, 34), (720, 50)])
def test_unusual_sizes_on_the_graphics_card(card, size):
    w, h = size
    a, b = (np.random.default_rng(k).integers(80, 120, (h * 3 // 2, w), dtype=np.uint8) for k in (1, 2))
    assert card.between(a, b, 2)[0].shape == a.shape
    assert np.abs(card.between(a, a.copy(), 2)[0].astype(int) - a).max() <= 1


def test_scene_cut_on_the_graphics_card(card):
    a, b = np.zeros((90, 160, 3), np.uint8), np.full((90, 160, 3), 255, np.uint8)
    frames = card.between(a, b, 4)
    assert frames[0] is a and frames[2] is b


@pytest.mark.parametrize("device, code", [("auto", 0), ("gpu", 1)])
def test_when_the_card_fails_the_processor_finishes_the_video(tmp_path, monkeypatch, device, code):
    from app.processing import run_chunk

    class Broken:
        card, workers = "Broken card", 1

        def between(self, a, b, factor):
            raise CardFailed("out of memory")

    real = run_chunk.create_interpolator
    monkeypatch.setattr(run_chunk, "create_interpolator", lambda *a: real(*a) if a[4] == "cpu" else Broken())
    monkeypatch.setattr(run_chunk.config, "ENGINE_DEVICE", device)
    monkeypatch.setattr(run_chunk.signal, "signal", lambda *_: None)
    source, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=1", "-pix_fmt", "yuv420p", source], check=True)
    task = {"jobId": 1, "chunkIndex": 0, "sourcePath": str(source), "startFrame": 0, "frameCount": 10, "last": True, "factor": 2,
            "mode": "flow", "fps": "10/1", "width": 64, "height": 48, "outputPath": str(output)}
    out = io.StringIO()
    assert run_chunk.main(io.StringIO(json.dumps(task)), out) == code
    last = json.loads(out.getvalue().splitlines()[-1])
    assert (last["event"], last.get("framesWritten")) == (("done", 19) if code == 0 else ("error", None))
