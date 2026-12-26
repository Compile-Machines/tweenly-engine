"""One chunk = one `python -m app.run_chunk` process. The math holds Python's lock, so separate processes are
what lets chunks run at the same time, and a crash or a cancel never touches the server.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Iterator

log = logging.getLogger("engine.worker")

ENGINE_DIR = Path(__file__).resolve().parents[1]
STOP_GRACE_SECONDS = 10
FINAL_EVENTS = {"done", "cancelled", "error"}


class ChunkProcess:
    """Runs one chunk task (the JSON fields listed in run_chunk.py) and gives back its events."""

    def __init__(self, task: dict, extra_env: dict[str, str] | None = None) -> None:
        self._stderr = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "app.run_chunk"], cwd=ENGINE_DIR, env={**os.environ, **(extra_env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr, text=True, encoding="utf-8")
        try:
            with self._proc.stdin as stdin:
                json.dump(task, stdin)
        except OSError:
            pass  # it died before reading: its exit code says why

    def events(self) -> Iterator[dict]:
        """Progress events, then exactly one of: done, cancelled, error."""
        final = None
        for line in self._proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                log.warning("not json: %s", line.rstrip())
                continue
            if event.get("event") in FINAL_EVENTS:
                final = event
            else:
                yield event
        code = self._proc.wait()
        self._proc.stdout.close()
        last_line = self._read_log()
        if final is None or (final["event"] == "done" and code != 0):
            final = {"event": "error", "message": f"engine exited with code {code}{': ' + last_line if last_line else ''}"}
        yield final

    def stop(self) -> None:
        """Asks it to stop, which also deletes the half-written file. Kills it when it doesn't listen."""
        if self._proc.poll() is None:
            self._proc.terminate()
            timer = threading.Timer(STOP_GRACE_SECONDS, self._proc.kill)
            timer.daemon = True
            timer.start()

    def wait(self) -> None:
        self._proc.wait()

    def _read_log(self) -> str:
        self._stderr.seek(0)
        lines = self._stderr.read().decode("utf-8", "replace").strip().splitlines()
        self._stderr.close()
        for line in lines:
            log.info("%s", line)
        return lines[-1] if lines else ""
