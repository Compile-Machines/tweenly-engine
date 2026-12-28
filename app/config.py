"""Algorithm settings, all from environment variables.

Only processing settings live here. The server's own settings are in server.py and local_api.py; in the Tweenly
cloud, retries, limits and service addresses belong to job-service.
"""
from __future__ import annotations

import os

# Optical flow is computed on a copy scaled so its longest side is at most this many pixels,
# then the flow is scaled back up. Motion estimation doesn't need full resolution; the warp still uses full-res pixels.
FLOW_MAX_SIDE = int(os.getenv("FLOW_MAX_SIDE", "640"))
# Flow quality preset: ultrafast | fast | medium (see native/src/flow.rs). medium = best quality.
FLOW_PRESET = os.getenv("FLOW_PRESET", "medium")
# Mean absolute difference (0-255) between two frames above which we treat it as a scene cut.
SCENE_CUT_THRESHOLD = float(os.getenv("SCENE_CUT_THRESHOLD", "40"))

# Where the math runs: cpu, gpu, or auto (a graphics card when there is a fast one)
ENGINE_DEVICE = os.getenv("ENGINE_DEVICE") or "auto"
# Pairs of frames one chunk works on at the same time. In the cloud, job-service sends more chunks instead.
ENGINE_WORKERS = int(os.getenv("ENGINE_WORKERS") or 1)
# CPU threads one chunk may give ffmpeg/x264. 0 = all cores.
# With N chunks at the same time set it to about cores / N, otherwise they fight over the same cores.
ENGINE_THREADS = int(os.getenv("ENGINE_THREADS", "0"))

# Encoder settings for each processed chunk. All chunks of a job MUST use the same settings,
# because media-service joins them without re-encoding.
X264_PRESET = os.getenv("X264_PRESET", "veryfast")
X264_CRF = int(os.getenv("X264_CRF", "18"))
