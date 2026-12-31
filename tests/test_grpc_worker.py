"""The worker over gRPC, with real ffmpeg and real chunk processes."""
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

grpc = pytest.importorskip("grpc")

from fastapi.testclient import TestClient
from google.protobuf.json_format import ParseDict

from app.api import engine_pb2 as pb
from app.api.grpc_worker import start
from app.api.server import create_app
from app.processing.video import probe
from app.processing.worker import Outputs
from test_server import KEY, chunk_task, make_clip

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
PROTO = Path(__file__).resolve().parents[1] / "proto"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("clip") / "clip.mp4", seconds=3)


def free_address() -> str:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{free.getsockname()[1]}"


@pytest.fixture(scope="module")
def run_chunk():
    address = free_address()
    server = start(address, KEY, Outputs())
    with grpc.insecure_channel(address) as channel:
        call = channel.unary_stream("/tweenly.engine.v1.Engine/RunChunk", request_serializer=pb.ChunkTask.SerializeToString,
                                    response_deserializer=pb.ChunkEvent.FromString)
        yield lambda task, key=KEY, timeout=30: call(task, metadata=[("x-engine-key", key)], timeout=timeout)
    server.stop(0)


def message(task: dict) -> pb.ChunkTask:
    return ParseDict(task, pb.ChunkTask())


def test_the_same_events_and_the_same_video(run_chunk, clip, tmp_path):
    # start_frame 0 and last false are not sent at all in protobuf: the engine must still get them
    events = list(run_chunk(message(chunk_task(clip, tmp_path / "grpc.mp4"))))
    assert [e.progress.frames_done for e in events if e.HasField("progress")] == list(range(1, 13))
    assert events[-1] == pb.ChunkEvent(done=pb.Done(frames_done=12, frames_written=24, output_path=str(tmp_path / "grpc.mp4")))

    direct = chunk_task(clip, tmp_path / "direct.mp4")
    subprocess.run([sys.executable, "-m", "app.processing.run_chunk"], input=json.dumps(direct), text=True, check=True, capture_output=True)
    assert (tmp_path / "grpc.mp4").read_bytes() == (tmp_path / "direct.mp4").read_bytes()


def test_preprocess_arrives(run_chunk, clip, tmp_path):
    plain, sharp = (chunk_task(clip, tmp_path / name, **extra) for name, extra in (("a.mp4", {}), ("b.mp4", {"preprocess": "sharpen"})))
    for task in (plain, sharp):
        assert list(run_chunk(message(task)))[-1].HasField("done")
    assert (tmp_path / "a.mp4").read_bytes() != (tmp_path / "b.mp4").read_bytes()


def test_a_wrong_key_is_refused(run_chunk, clip, tmp_path):
    for key in ("other", ""):
        with pytest.raises(grpc.RpcError) as error:
            list(run_chunk(message(chunk_task(clip, tmp_path / "o.mp4")), key=key))
        assert error.value.code() == grpc.StatusCode.UNAUTHENTICATED
    assert not (tmp_path / "o.mp4").exists()


def test_errors(run_chunk, clip, tmp_path):
    for task in (chunk_task("missing.mp4", tmp_path / "o.mp4"), chunk_task(clip, tmp_path / "o.mp4", factor=20)):
        assert list(run_chunk(message(task)))[-1].error.message


@pytest.mark.parametrize("how", ["cancel", "deadline"])
def test_ending_the_call_stops_the_chunk_and_a_retry_works(run_chunk, tmp_path, how):
    big = make_clip(tmp_path / "big.mp4", seconds=4, size="640x480", sound=False)
    out = tmp_path / "out.mp4"
    task = chunk_task(big, out, frameCount=90, factor=8, width=640, height=480)
    if how == "cancel":
        events = run_chunk(message(task))
        next(events)
        events.cancel()
    else:
        with pytest.raises(grpc.RpcError) as error:
            list(run_chunk(message(task), timeout=2))
        assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED

    # 90 pairs at 8x would take much longer than this: the first run must really be gone
    for _ in range(100):
        if not out.exists():
            break
        time.sleep(0.1)
    assert not out.exists()
    retry = {**task, "frameCount": 2, "factor": 2, "mode": "blend"}
    assert list(run_chunk(message(retry)))[-1].HasField("done")
    assert probe(str(out)).frames == 4


def test_it_runs_as_long_as_the_http_server():
    address = free_address()

    def answers():
        with grpc.insecure_channel(address) as channel:
            try:
                list(channel.unary_stream("/tweenly.engine.v1.Engine/RunChunk")(b"", timeout=5))
            except grpc.RpcError as error:
                return error.code()

    with TestClient(create_app(KEY, grpc_address=address)):
        assert answers() == grpc.StatusCode.UNAUTHENTICATED
    assert answers() == grpc.StatusCode.UNAVAILABLE


def test_the_generated_code_is_up_to_date(tmp_path):
    pytest.importorskip("grpc_tools")
    subprocess.run([sys.executable, "-m", "grpc_tools.protoc", "-I", str(PROTO), f"--python_out={tmp_path}", str(PROTO / "engine.proto")], check=True)
    expected = (tmp_path / "engine_pb2.py").read_text().splitlines()
    assert (PROTO.parent / "app/api/engine_pb2.py").read_text().splitlines() == expected
