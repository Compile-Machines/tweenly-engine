"""The engine over HTTP.

    python -m app.server          http://127.0.0.1:8000

It is one of two things, never both:

  local API   the default. /v1/videos, for your own programs (local_api.py). No key, no limits.
  worker      when ENGINE_KEY is set. Only for Tweenly's job-service, which sends one chunk at a time by file path on
              a disk they share. Paths are trusted, so keep it off the internet. Chunks come in over gRPC
              (grpc_worker.py, port 9000). POST /internal/chunks does the same for a job-service from before gRPC.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from anyio import to_thread
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException

from .. import __version__
from .errors import ApiError
from .local_api import Videos, data_folder, router
from ..processing.video import VideoError, require_ffmpeg
from ..processing.worker import Outputs


def _add_worker(app: FastAPI, key: str, outputs: Outputs) -> None:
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


def _with_grpc(address: str, key: str, outputs: Outputs):
    """Runs the gRPC server for as long as the HTTP one. Not after uvicorn.run(): on SIGTERM that never returns."""
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        from .grpc_worker import start  # only the worker needs grpcio
        server = start(address, key, outputs)
        try:
            yield
        finally:
            await to_thread.run_sync(server.stop(grace=5).wait)

    return lifespan


def create_app(engine_key: str | None = None, videos: Videos | None = None, grpc_address: str | None = None) -> FastAPI:
    """grpc_address, such as "0.0.0.0:9000", is only for the worker."""
    worker = bool(engine_key)
    outputs = Outputs()
    app = FastAPI(title="Tweenly engine", version=__version__, docs_url=None if worker else "/docs", redoc_url=None,
                  openapi_url=None if worker else "/openapi.json",
                  lifespan=_with_grpc(grpc_address, engine_key, outputs) if worker and grpc_address else None)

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
        _add_worker(app, engine_key, outputs)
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
    host = os.getenv("HOST", "127.0.0.1")
    app = create_app(os.getenv("ENGINE_KEY") or None, grpc_address=f"{host}:{int(os.getenv('GRPC_PORT', '9000'))}")
    uvicorn.run(app, host=host, port=int(os.getenv("PORT", "8000")), log_level="warning", timeout_graceful_shutdown=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
