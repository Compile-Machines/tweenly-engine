<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img src="docs/logo-light.svg" alt="Tweenly logo" height="64">
</picture>

# tweenly-engine

**A hand-written motion engine that gives any video more frames.** No pretrained models, no GPU needed, no account, no limits.

It turns a video into a smoother one, with 2 to 8 times the frames, or into real slow motion. It runs completely on your own computer: from a command, from Python, or as a local API.

![The same hidden frame, remade by each program](benchmark/comparison.jpg)

We hide real frames and let each program remake them. The average over 14 clips, higher is better:

| | Tweenly | RIFE 4.6 (trained model) | FFmpeg | Cross-fade |
| --- | --- | --- | --- | --- |
| PSNR | 32.29 | **32.37** | 31.41 | 25.64 |
| SSIM | 0.9018 | **0.9045** | 0.8902 | 0.6920 |

Tweenly is the closest of the four on 8 of the 14 clips. [All results, and where we lose](benchmark/README.md).

## Install

You need Python 3.11 or newer and [FFmpeg](https://ffmpeg.org/download.html) (Windows: `winget install Gyan.FFmpeg`, Mac: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`).

```sh
pip install https://github.com/Compile-Machines/tweenly-engine/archive/refs/heads/main.zip
```

## Use it

**As a command**

```sh
tweenly input.mp4 output.mp4 --factor 4
```

**In Python**

```python
import tweenly

tweenly.interpolate("input.mp4", "output.mp4", factor=4)
```

**As a local API**, for programs in any language

```sh
tweenly serve
```

```sh
curl "http://localhost:8000/v1/videos?factor=4" -F "file=@input.mp4"
curl "http://localhost:8000/v1/videos/ID"
curl "http://localhost:8000/v1/videos/ID/content" -o output.mp4
```

In Windows PowerShell, type `curl.exe`. `ID` is the `id` in the first answer. Wait until `status` is `completed` before you download. You can also try every request in the browser at http://localhost:8000/docs.

The first video takes some seconds longer, because the math is compiled for your processor once.

## Docker

```sh
git clone https://github.com/Compile-Machines/tweenly-engine.git
cd tweenly-engine
docker build -t tweenly-engine .
docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data tweenly-engine
```

This starts the local API. Keep `127.0.0.1` in the command. There is no password, so without it everybody on your network can use the engine.

Every [release](https://github.com/Compile-Machines/tweenly-engine/releases) also has a ready-made image, `ghcr.io/compile-machines/tweenly-engine`.

## Don't want to run it yourself?

[Tweenly](https://tweenly.jianofreo.com) runs this same engine for you, with a website and a cloud API. You pay for our servers and the convenience, not for a better engine: nothing is held back here. The website and everything around it is in [tweenly-aiws](https://github.com/Compile-Machines/tweenly-aiws).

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

It is ordinary math, written by us pixel by pixel in Python, with no learned weights. [Numba](https://numba.pydata.org) turns it into machine code. FFmpeg only decodes the frames and encodes them back to video.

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
    up --> warp["Backward warp of A and B to t<br/>(Catmull–Rom sampling)"]
    warp --> blend["Occlusion-aware weighted blend"]
    dup --> io_out
    blend --> io_out["FFmpeg encode pipe → chunk video"]
```

All the math lives in `app/engine/`. `app/flow.py` wires it together.

| Module | Hand-written piece |
| --- | --- |
| `engine/compiled.py` | How Numba compiles the loops |
| `engine/image.py` | Grayscale (BT.601), central-difference gradients |
| `engine/pyramid.py` | Separable Gaussian and box filters, 2x pyramid |
| `engine/warp.py` | Bilinear sampling (`remap`) with edge clamping; flow upscaling |
| `engine/flow.py` | Block matching, robust (Charbonnier-weighted) pyramidal Lucas–Kanade, candidate selection, PatchMatch-style propagation, median-of-9 sorting network |
| `engine/occlusion.py` | Forward–backward consistency check (Sundaram et al.) → soft occlusion masks |
| `engine/project.py` | Flow projection to time t (Baker et al.): forward splatting with a z-buffer (photo-consistency + foreground heuristic), hole filling |
| `engine/interpolate.py` | Occlusion-aware warp-and-blend at time t, with Catmull–Rom sampling |
| `ffmpeg_io.py` | Raw-frame pipes in and out of FFmpeg (I/O only) |

Quality presets (`FLOW_PRESET`): `medium` (default, best), `fast`, `ultrafast`.

**Measured speed**, without reading and writing the video (one core of an Intel i5-12450HX, `medium` preset):

| Source | x2 | x4 |
| --- | --- | --- |
| 640×360 | 4.4 source frames/s | 4.2 source frames/s |
| 1280×720 | 3.9 | 2.4 |
| 1920×1080 | 3.2 | 1.6 |

A video is split into chunks that run at the same time (`ENGINE_WORKERS`). With 6 workers on that laptop, 126 frames of 1280×718 became 501 in 12 seconds.

Chunks overlap by one frame so their boundaries are seamless: concatenating every chunk gives exactly `(N − 1) × factor + 1` frames.

## Working on the engine

```sh
pip install -r requirements-dev.txt
python -m pytest -q
python -m benchmark.run --methods tweenly
```

The code is in `app/`, and is called `tweenly` once it is installed. A change to the math has to keep or raise the benchmark score; GitHub checks that on every push.

To make a release, change `__version__` in `app/__init__.py`, push, and then push a tag with the same number:

```sh
git tag v1.1.0
git push origin v1.1.0
```

## Licence

[Apache-2.0](LICENSE). Copyright 2026 Jiano Freo. You can use it in your own products, also commercial and closed ones.
