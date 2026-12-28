"""The HTTP side of the engine, with real ffmpeg and real chunk processes."""
import json
import shutil
import subprocess
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.api.local_api import Videos
from app.api.server import create_app
from app.processing.video import probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
KEY = "test-engine-key"


def make_clip(path, seconds=1, size="96x64", sound=True):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=24:duration={seconds}",
                    *(["-f", "lavfi", "-i", f"sine=duration={seconds}"] if sound else []),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", *(["-c:a", "aac"] if sound else []), str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("clip") / "my clip.mp4", seconds=3)


def wait_for(client, video_id, *statuses, seconds=40):
    for _ in range(seconds * 10):
        video = client.get(f"/v1/videos/{video_id}").json()
        if video["status"] in statuses:
            return video
        time.sleep(0.1)
    raise AssertionError(f"still {video['status']}")


def send(client, path, **params):
    with open(path, "rb") as fh:
        return client.post("/v1/videos", params=params, files={"file": (path.name, fh, "video/mp4")})


def test_local_api_from_upload_to_delete(clip, tmp_path):
    client = TestClient(create_app(videos=Videos(tmp_path)))
    created = send(client, clip, factor=3)
    assert created.status_code == 201
    assert created.json()["source"] == {"file_name": "my clip.mp4", "width": 96, "height": 64, "fps": 24.0, "duration_seconds": 3.0}
    video_id = created.json()["id"]

    done = wait_for(client, video_id, "completed", "failed")
    assert done["error"] is None and done["progress"] == 100 and done["output"]["fps"] == 72
    content = client.get(done["output"]["url"])
    assert "my%20clip_3x.mp4" in content.headers["content-disposition"] or "my clip_3x.mp4" in content.headers["content-disposition"]
    (tmp_path / "result.mp4").write_bytes(content.content)
    result = probe(str(tmp_path / "result.mp4"))
    assert result.frames == (72 - 1) * 3 + 1 and result.has_audio
    assert client.get(done["output"]["url"], headers={"Range": "bytes=0-9"}).status_code == 206

    # Finished videos are still there after a restart
    assert Videos(tmp_path).get(video_id)["status"] == "completed"
    assert [v["id"] for v in client.get("/v1/videos").json()["data"]] == [video_id]
    assert client.delete(f"/v1/videos/{video_id}").status_code == 204
    assert client.get(f"/v1/videos/{video_id}").json()["error"]["code"] == "not_found"
    assert not (tmp_path / video_id).exists()


def test_deleting_stops_the_work(tmp_path):
    big = make_clip(tmp_path / "big.mp4", seconds=6, size="640x480", sound=False)
    client = TestClient(create_app(videos=Videos(tmp_path / "videos")))
    video_id = send(client, big, factor=8).json()["id"]
    wait_for(client, video_id, "processing")
    assert client.get(f"/v1/videos/{video_id}/content").status_code == 409
    client.delete(f"/v1/videos/{video_id}")
    for _ in range(100):
        if not (tmp_path / "videos" / video_id).exists():
            return
        time.sleep(0.1)
    raise AssertionError("the folder is still there")


def test_bad_requests(clip, tmp_path):
    client = TestClient(create_app(videos=Videos(tmp_path / "videos")))
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    assert send(client, text).json()["error"] == {"code": "invalid_video", "message": "This file is not a readable video"}
    assert list((tmp_path / "videos").iterdir()) == []
    assert send(client, clip, factor=9).status_code == 400
    assert send(client, clip, preprocess="magic").json()["error"]["code"] == "invalid_request"
    assert client.post("/v1/videos").status_code == 400
    assert client.get("/v1/videos", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_the_two_modes_do_not_mix(tmp_path):
    local = TestClient(create_app(videos=Videos(tmp_path)))
    assert local.post("/internal/chunks", json={}).status_code == 404
    worker = TestClient(create_app(KEY))
    assert worker.get("/v1/videos").status_code == 404
    assert worker.get("/docs").status_code == 404
    assert worker.post("/internal/chunks", json={}).status_code == 401
    assert worker.get("/health").json()["status"] == "UP"


def chunk_task(clip, out, **overrides):
    return {"jobId": 7, "chunkIndex": 0, "sourcePath": str(clip), "startFrame": 0, "frameCount": 12, "last": False,
            "factor": 2, "mode": "flow", "fps": "24/1", "width": 96, "height": 64, "outputPath": str(out), **overrides}


def test_worker_streams_the_same_events_and_the_same_video(clip, tmp_path):
    task = chunk_task(clip, tmp_path / "http.mp4")
    answer = TestClient(create_app(KEY)).post("/internal/chunks", json=task, headers={"X-Engine-Key": KEY})
    events = [json.loads(line) for line in answer.text.splitlines()]
    assert [e["framesDone"] for e in events if e["event"] == "progress"] == list(range(1, 13))
    assert events[-1] == {"event": "done", "framesDone": 12, "framesWritten": 24, "outputPath": str(tmp_path / "http.mp4")}

    import sys
    direct = chunk_task(clip, tmp_path / "direct.mp4")
    subprocess.run([sys.executable, "-m", "app.processing.run_chunk"], input=json.dumps(direct), text=True, check=True, capture_output=True)
    assert (tmp_path / "http.mp4").read_bytes() == (tmp_path / "direct.mp4").read_bytes()


def test_worker_reports_errors(clip, tmp_path):
    client = TestClient(create_app(KEY))
    for task in (chunk_task("missing.mp4", tmp_path / "o.mp4"), chunk_task(clip, tmp_path / "o.mp4", factor=20)):
        events = [json.loads(line) for line in client.post("/internal/chunks", json=task, headers={"X-Engine-Key": KEY}).text.splitlines()]
        assert events[-1]["event"] == "error" and events[-1]["message"]


def test_hanging_up_stops_the_chunk_and_a_retry_works(tmp_path):
    big = make_clip(tmp_path / "big.mp4", seconds=4, size="640x480", sound=False)
    task = chunk_task(big, tmp_path / "out.mp4", frameCount=90, factor=8, width=640, height=480)
    server = uvicorn.Server(uvicorn.Config(create_app(KEY), port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/internal/chunks"
    try:
        with httpx.stream("POST", url, json=task, headers={"X-Engine-Key": KEY}, timeout=30) as answer:
            next(answer.iter_lines())
        # 90 pairs at 8x would take much longer than this: the first run must really be gone
        started = time.monotonic()
        retry = {**task, "frameCount": 2, "factor": 2, "mode": "blend"}
        events = httpx.post(url, json=retry, headers={"X-Engine-Key": KEY}, timeout=30).text.splitlines()
        assert json.loads(events[-1])["event"] == "done" and time.monotonic() - started < 15
        assert probe(str(tmp_path / "out.mp4")).frames == 4
    finally:
        server.should_exit = True
        thread.join(10)
