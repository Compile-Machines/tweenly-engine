"""The worker over gRPC: job-service sends chunks here (proto/engine.proto). server.py starts it when ENGINE_KEY is set.

engine_pb2.py is generated. The method is registered by hand instead of with a generated engine_pb2_grpc.py, because
that file only finds engine_pb2 as a top-level module, and this package is called app here and tweenly once installed.
"""
from __future__ import annotations

import hmac
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import grpc
from google.protobuf.json_format import MessageToDict

from . import engine_pb2 as pb
from ..processing.worker import Outputs

SERVICE = "tweenly.engine.v1.Engine"
# A chunk keeps one thread for as long as it runs. How many run at once is job-service's choice, so this is only a ceiling.
MAX_CHUNKS = 40


def _message(event: dict) -> pb.ChunkEvent:
    """One event of run_chunk.py as a protobuf message."""
    kind = event["event"]
    if kind == "progress":
        return pb.ChunkEvent(progress=pb.Progress(frames_done=event["framesDone"]))
    if kind == "done":
        return pb.ChunkEvent(done=pb.Done(frames_done=event["framesDone"], frames_written=event["framesWritten"],
                                          output_path=event["outputPath"]))
    if kind == "cancelled":
        return pb.ChunkEvent(cancelled=pb.Cancelled())
    return pb.ChunkEvent(error=pb.Error(message=event.get("message", "")))


def _run_chunk(key: str, outputs: Outputs):
    def run_chunk(request: pb.ChunkTask, context: grpc.ServicerContext) -> Iterator[pb.ChunkEvent]:
        sent = str(dict(context.invocation_metadata()).get("x-engine-key", ""))
        if not hmac.compare_digest(sent.encode(), key.encode()):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "Wrong engine key")

        # The camelCase fields run_chunk.py reads. Without the option, startFrame 0 and last false would be left out
        task = MessageToDict(request, always_print_fields_with_no_presence=True)
        chunk = outputs.start(task)
        # Called when the call ends for any reason: cancelled, timed out, job-service gone. Does nothing after "done"
        if not context.add_callback(chunk.stop):
            chunk.stop()  # it ended while we were starting
        for event in chunk.events():
            yield _message(event)
        outputs.finish(task, chunk)

    return run_chunk


def start(address: str, key: str, outputs: Outputs) -> grpc.Server:
    server = grpc.server(ThreadPoolExecutor(MAX_CHUNKS, thread_name_prefix="grpc-chunk"))
    server.add_generic_rpc_handlers([grpc.method_handlers_generic_handler(SERVICE, {
        "RunChunk": grpc.unary_stream_rpc_method_handler(
            _run_chunk(key, outputs), request_deserializer=pb.ChunkTask.FromString,
            response_serializer=pb.ChunkEvent.SerializeToString),
    })])
    if not server.add_insecure_port(address):
        raise RuntimeError(f"Could not open {address}")
    server.start()
    return server
