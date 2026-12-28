"""The /v1 API on your own computer. Same requests and answers as the Tweenly cloud, without a key or limits.

Every video has its own folder with the upload, the result and video.json, so finished videos survive a restart.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Query, UploadFile
from fastapi.responses import FileResponse, Response

from .errors import ApiError
from ..processing.ffmpeg_io import parse_preprocess
from ..processing.pipeline import Cancelled
from ..processing.video import VideoError, probe, process_video

log = logging.getLogger("engine.api")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class Videos:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._videos: dict[str, dict] = {}
        self._deleted: set[str] = set()
        self._lock = threading.Lock()
        self._queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")  # one at a time, each uses many cores
        root.mkdir(parents=True, exist_ok=True)
        for saved in sorted(root.glob("*/video.json")):
            video = json.loads(saved.read_text("utf-8"))
            if video["status"] in ("queued", "processing"):
                video.update(status="failed", error="The engine was restarted. Send the video again.")
            self._videos[video["id"]] = video

    def folder(self, video_id: str) -> Path:
        return self.root / video_id

    def get(self, video_id: str) -> dict:
        with self._lock:
            video = self._videos.get(video_id)
            if video is None:
                raise ApiError(404, "not_found", f"Video {video_id} not found")
            return dict(video)

    def all(self) -> list[dict]:
        with self._lock:
            return sorted((dict(video) for video in self._videos.values()), key=lambda v: v["created_at"], reverse=True)

    def add(self, file: UploadFile, factor: int, mode: str, preprocess: list[str]) -> dict:
        video_id = uuid.uuid4().hex
        folder = self.folder(video_id)
        folder.mkdir()
        try:
            source = folder / "source"
            with source.open("wb") as fh:
                shutil.copyfileobj(file.file, fh, 1024 * 1024)
            info = probe(str(source))
        except BaseException as exc:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(exc, VideoError):
                raise ApiError(422, "invalid_video", str(exc)) from None
            raise
        fps = float(Fraction(info.fps))
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path((file.filename or "").replace("\\", "/")).name) or "video.mp4"
        video = {
            "id": video_id, "status": "queued", "progress": 0, "error": None,
            "factor": factor, "mode": mode, "preprocess": preprocess,
            "source": {"file_name": name, "width": info.width, "height": info.height, "fps": round(fps, 2),
                       "duration_seconds": round(info.duration, 2)},
            "output": None, "created_at": _now(), "expires_at": None,
        }
        with self._lock:
            self._videos[video_id] = video
            self._save(video)
            answer = dict(video)
        self._queue.submit(self._process, video_id, info)
        return answer

    def delete(self, video_id: str) -> None:
        with self._lock:
            video = self._videos.pop(video_id, None)
            if video is None:
                raise ApiError(404, "not_found", f"Video {video_id} not found")
            self._deleted.add(video_id)
            busy = video["status"] == "processing"
        if not busy:  # otherwise _process removes it, once nothing writes there anymore
            shutil.rmtree(self.folder(video_id), ignore_errors=True)

    def _update(self, video_id: str, save: bool = True, **fields) -> None:
        with self._lock:
            video = self._videos.get(video_id)
            if video is not None:
                video.update(fields)
                if save:
                    self._save(video)

    def _save(self, video: dict) -> None:
        (self.folder(video["id"]) / "video.json").write_text(json.dumps(video), "utf-8")

    def _process(self, video_id: str, info) -> None:
        gone = lambda: video_id in self._deleted  # noqa: E731
        folder = self.folder(video_id)
        with self._lock:
            video = self._videos.get(video_id)
            if video is None:
                return
            video["status"] = "processing"
            self._save(video)
            task = dict(video)
        try:
            output = folder / "output.mp4"
            process_video(str(folder / "source"), str(output), info, task["factor"], task["mode"], ",".join(task["preprocess"]),
                          progress=lambda done: self._update(video_id, save=False, progress=int(done * 99)), should_stop=gone)
            self._update(video_id, status="completed", progress=100, output={
                "fps": round(float(Fraction(info.fps)) * task["factor"], 2), "size_bytes": output.stat().st_size,
                "url": f"/v1/videos/{video_id}/content"})
        except Cancelled:
            pass
        except VideoError as exc:
            self._update(video_id, status="failed", error=str(exc))
        except Exception:  # noqa: BLE001 - one bad video must not stop the queue
            log.exception("video %s failed", video_id)
            self._update(video_id, status="failed", error="The video could not be processed. The engine's log says why.")
        if gone():
            shutil.rmtree(folder, ignore_errors=True)


def data_folder() -> Path:
    return Path(os.getenv("ENGINE_DATA") or Path(tempfile.gettempdir()) / "tweenly-engine") / "videos"


def router(videos: Videos) -> APIRouter:
    api = APIRouter(prefix="/v1")

    @api.post("/videos", status_code=201)
    def create(file: UploadFile, factor: int = Query(2, ge=2, le=8), mode: Literal["flow", "blend"] = "flow", preprocess: str = ""):
        try:
            steps = parse_preprocess(preprocess)
        except ValueError as exc:
            raise ApiError(400, "invalid_request", str(exc)) from None
        return videos.add(file, factor, mode, steps)

    @api.get("/videos")
    def list_videos():
        return {"data": videos.all()}

    @api.get("/videos/{video_id}")
    def get(video_id: str):
        return videos.get(video_id)

    @api.get("/videos/{video_id}/content")
    def content(video_id: str):
        video = videos.get(video_id)
        if video["status"] != "completed":
            raise ApiError(409, "not_ready", "The video is not ready yet")
        name = f"{Path(video['source']['file_name']).stem}_{video['factor']}x.mp4"
        return FileResponse(videos.folder(video_id) / "output.mp4", media_type="video/mp4", filename=name)

    @api.delete("/videos/{video_id}", status_code=204)
    def delete(video_id: str):
        videos.delete(video_id)
        return Response(status_code=204)

    return api
