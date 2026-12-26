# tweenly-engine

Part of [Tweenly](https://github.com/Compile-Machines/tweenly-aiws). This is the part that makes the new frames, and it works on its own.

It turns a video into a smoother one: 2 to 8 times the frames, with hand-written optical flow in Python and NumPy. No pretrained models, no GPU, no account, no limits.

## Run it with Docker

```sh
git clone https://github.com/Compile-Machines/tweenly-engine.git
cd tweenly-engine
docker build -t tweenly-engine .
docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data tweenly-engine
```

Then, in another terminal (in Windows PowerShell, type `curl.exe`):

```sh
curl "http://localhost:8000/v1/videos?factor=4" -F "file=@input.mp4"
curl "http://localhost:8000/v1/videos/ID"
curl "http://localhost:8000/v1/videos/ID/content" -o output.mp4
```

`ID` is the `id` in the first answer. Wait until `status` is `completed` before you download. You can also try every request in the browser at http://localhost:8000/docs.

Keep `127.0.0.1` in the command. There is no password, so without it everybody on your network can use the engine.

## Run it without Docker

You need Python 3.11 to 3.13 and [FFmpeg](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` must work in your terminal).

```sh
pip install -r requirements.txt
python -m app.server
```

Or make one video, without a server:

```sh
python -m app.cli input.mp4 output.mp4 --factor 4
```

## The API

It takes the same requests as the Tweenly cloud API. To move between the two, change the address and add or remove the key.

| Request | |
| --- | --- |
| `POST /v1/videos` | Send a video, in a form field called `file` |
| `GET /v1/videos` | Your videos, newest first |
| `GET /v1/videos/{id}` | Status and progress |
| `GET /v1/videos/{id}/content` | Download the result |
| `DELETE /v1/videos/{id}` | Stop it if it is running, and remove it |

Options, in the address of the `POST`:

| Option | Values | Default |
| --- | --- | --- |
| `factor` | 2 to 8 | 2 |
| `mode` | `flow` (follows the motion) or `blend` (a fast cross-fade) | `flow` |
| `preprocess` | `denoise`, `deband`, `sharpen`, separated by commas | none |

Errors look like `{"error": {"code": "invalid_video", "message": "..."}}`. Videos stay until you delete them.

## Settings

Environment variables. With Docker, add them as `-e NAME=value`.

| Name | Default | |
| --- | --- | --- |
| `ENGINE_WORKERS` | chosen from your processor | Chunks made at the same time. More is faster and uses more memory |
| `FLOW_PRESET` | `medium` | `fast` and `ultrafast` are quicker and less exact |
| `FLOW_MAX_SIDE` | `640` | Size at which motion is measured. Higher can follow small details, and is slower |
| `ENGINE_DATA` | `/data` in Docker | Where the videos are kept |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | In Docker, `HOST` is `0.0.0.0` inside the container |
| `ENGINE_KEY` | empty | Only for the Tweenly cloud. When set, `/v1` is off and the engine only takes chunks from job-service |

## How it works

All the "AI" is ordinary math written by us in NumPy, with no learned weights. FFmpeg only decodes frames into NumPy arrays and encodes them back to video.

```mermaid
flowchart TB
    io_in["FFmpeg decode pipe → frames as NumPy arrays"] --> pyr["Grayscale + Gaussian pyramid<br/>(our own blur + downsample)"]
    pyr --> scene{"Scene cut?<br/>mean |A − B| > threshold"}
    scene -- yes --> dup["Repeat nearest frame, no warping"]
    scene -- no --> bm["Block matching on the coarsest level<br/>(exhaustive integer search)"]
    bm --> lk["Coarse-to-fine robust Lucas–Kanade<br/>A→B and B→A, solved at ≤ 640 px"]
    lk --> prop["Candidate selection + PatchMatch-style propagation<br/>3×3 median (sorting network)"]
    prop --> occ["Occlusion masks<br/>forward–backward consistency"]
    occ --> proj["For each t: project flow to time t<br/>(forward splatting, z-buffer, hole filling)"]
    proj --> up["Upscale flow to full resolution"]
    up --> warp["Bilinear backward warp of A and B to t<br/>(our own remap)"]
    warp --> blend["Occlusion-aware weighted blend"]
    dup --> io_out
    blend --> io_out["FFmpeg encode pipe → chunk video"]
```

All the math lives in `app/engine/`. `app/flow.py` wires it together.

| Module | Hand-written piece |
| --- | --- |
| `engine/image.py` | Grayscale (BT.601), central-difference gradients |
| `engine/pyramid.py` | Separable Gaussian blur, box filter (shifted sums / cumulative sums), 2x pyramid |
| `engine/warp.py` | Vectorised bilinear sampling (`remap`) with edge clamping; flow upscaling |
| `engine/flow.py` | Block matching, robust (Charbonnier-weighted) pyramidal Lucas–Kanade, candidate selection, PatchMatch-style propagation, median-of-9 sorting network |
| `engine/occlusion.py` | Forward–backward consistency check (Sundaram et al.) → soft occlusion masks |
| `engine/project.py` | Flow projection to time t (Baker et al.): forward splatting with a z-buffer (photo-consistency + foreground heuristic), hole filling |
| `engine/interpolate.py` | Occlusion-aware warp-and-blend at time t |
| `ffmpeg_io.py` | Raw-frame pipes in and out of FFmpeg (I/O only) |

Quality presets (`FLOW_PRESET`): `medium` (default, best), `fast`, `ultrafast`.

**Measured speed** (one engine thread, one CPU core for the math, `medium` preset):

| Source | x2 | x4 |
| --- | --- | --- |
| 640×360 | ~1.4 source frames/s | ~1.2 source frames/s |
| 1280×720 | ~1.1 | ~0.7 |
| 1920×1080 | ~1.0 | ~0.5 |

Pure NumPy is roughly 10× slower than OpenCV's C++. We make up for it by splitting a video into chunks that run at the same time (`ENGINE_WORKERS`).

Chunks overlap by one frame so their boundaries are seamless: concatenating every chunk gives exactly `(N − 1) × factor + 1` frames.

## Tests

```sh
pip install -r requirements-dev.txt
python -m pytest -q
```

## Licence

[Apache-2.0](LICENSE). Copyright 2026 Jiano Freo. You can use it in your own products, also commercial and closed ones.
