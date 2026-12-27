"""The engine over HTTP.

    python -m app.server          http://127.0.0.1:8000

It is one of two things, never both:

  local API   the default. /v1/videos, for your own programs (local_api.py). No key, no limits.
  worker      when ENGINE_KEY is set. Only POST /internal/chunks, for Tweenly's job-service, which sends one chunk
              at a time by file path on a disk they share. Paths are trusted, so keep it off the internet.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import sys
import threading

import uvicorn
from anyio import to_thread
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException

from . import __version__
from .errors import ApiError
from .flow import warm_up
from .local_api import Videos, data_folder, router
from .video import VideoError, require_ffmpeg
from .worker import ChunkProcess



class _Outputs:
    """One process per output file: a retry waits until the attempt before it has stopped writing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy: dict[str, ChunkProcess] = {}

    def start(self, task: dict) -> ChunkProcess:
        path = str(task.get("outputPath"))
        with self._lock:
            previous = self._busy.pop(path, None)
        if previous is not None:
            previous.stop()
            previous.wait()
        chunk = ChunkProcess(task)
        with self._lock:
            self._busy[path] = chunk
        return chunk

    def finish(self, task: dict, chunk: ChunkProcess) -> None:
        path = str(task.get("outputPath"))
        with self._lock:
            if self._busy.get(path) is chunk:
                del self._busy[path]


def _add_worker(app: FastAPI, key: str) -> None:
    outputs = _Outputs()

    @app.post("/internal/chunks", include_in_schema=False)
    async def run_chunk(request: Request):
        """The task as JSON in, one JSON event per line out (run_chunk.py). Closing the connection stops the chunk."""
        if not hmac.compare_digest(request.headers.get("x-engine-key", "").encode(), key.encode()):
            raise ApiError(401, "unauthorized", "Wrong engine key")
        try:
            task = await request.json()
            assert isinstance(task, dict)
        except (ValueError, AssertionError):
            raise ApiError(400, "invalid_request", "Send the chunk task as JSON") from None

        chunk = await to_thread.run_sync(outputs.start, task)

        async def lines():
            events = chunk.events()
            finished = False
            try:
                while (event := await to_thread.run_sync(next, events, None, abandon_on_cancel=True)) is not None:
                    yield json.dumps(event) + "\n"
                finished = True
            finally:
                if finished:
                    outputs.finish(task, chunk)
                else:
                    chunk.stop()  # job-service hung up: cancelled, timed out or restarted

        return StreamingResponse(lines(), media_type="application/x-ndjson")


def create_app(engine_key: str | None = None, videos: Videos | None = None) -> FastAPI:
    worker = bool(engine_key)
    app = FastAPI(title="Tweenly engine", version=__version__, docs_url=None if worker else "/docs", redoc_url=None,
                  openapi_url=None if worker else "/openapi.json")

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, exc: ApiError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, exc.status)

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException):
        code = "not_found" if exc.status_code == 404 else "invalid_request"
        return JSONResponse({"error": {"code": code, "message": str(exc.detail)}}, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        return JSONResponse({"error": {"code": "invalid_request", "message": f"{first['loc'][-1]}: {first['msg']}"}}, 400)

    @app.middleware("http")
    async def no_other_websites(request: Request, call_next):
        """A website open in your browser could otherwise send videos to this computer."""
        if request.headers.get("sec-fetch-site") == "cross-site" and request.url.path.startswith("/v1"):
            return JSONResponse({"error": {"code": "forbidden", "message": "Call the engine from your server, not from a web page"}}, 403)
        return await call_next(request)

    @app.get("/health", include_in_schema=False)
    async def health():
        return {"status": "UP", "version": __version__}

    if worker:
        _add_worker(app, engine_key)
    else:
        app.include_router(router(videos or Videos(data_folder())))
    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        require_ffmpeg()
    except VideoError as exc:
        print(exc, file=sys.stderr)
        return 1
    threading.Thread(target=warm_up, name="warm-up", daemon=True).start()  # so the first video doesn't have to wait
    uvicorn.run(create_app(os.getenv("ENGINE_KEY") or None), host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")),
                log_level="warning", timeout_graceful_shutdown=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
