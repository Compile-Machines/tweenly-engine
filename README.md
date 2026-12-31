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
| SSIM | 0.9021 | **0.9045** | 0.8902 | 0.6920 |

Tweenly is the closest of the four on 8 of the 14 clips. [All results, and where we lose](benchmark/README.md).

## Install

You need Python 3.11 or newer and [FFmpeg](https://ffmpeg.org/download.html) (Windows: `winget install Gyan.FFmpeg`, Mac: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`).

```sh
pip install tweenly-engine==1.2.0 --find-links https://github.com/Compile-Machines/tweenly-engine/releases/expanded_assets/v1.2.0
```

This is ready to run on Windows and Linux. On a Mac, some releases have no ready-made package: then the same command builds it, and you need [Rust](https://rustup.rs) for that. To install the newest code instead, get [Rust](https://rustup.rs) and use `pip install https://github.com/Compile-Machines/tweenly-engine/archive/refs/heads/main.zip`, which takes a few minutes.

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

**With a graphics card**

A separate NVIDIA or AMD card, or a Mac, is used automatically. The result has the same quality. Choose it yourself with `--device cpu` or `--device gpu`, or `device="cpu"` in Python. If the card fails, for example because its memory is full, the processor finishes the video.

## Docker

```sh
git clone https://github.com/Compile-Machines/tweenly-engine.git
cd tweenly-engine
docker build -t tweenly-engine .
docker run -p 127.0.0.1:8000:8000 -v tweenly-videos:/data tweenly-engine
```

This starts the local API, on the processor. Keep `127.0.0.1` in the command. There is no password, so without it everybody on your network can use the engine.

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
| `ENGINE_DEVICE` | `auto` | `cpu`, `gpu`, or `auto`: a graphics card if there is a fast one |
| `ENGINE_WORKERS` | half of your processor's threads | Frames worked on at the same time. More is faster and uses more memory |
| `FLOW_PRESET` | `medium` | `fast` and `ultrafast` are quicker and less exact |
| `FLOW_MAX_SIDE` | `640` | Size at which motion is measured. Higher can follow small details, and is slower |
| `ENGINE_DATA` | `/data` in Docker | Where the videos are kept |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | In Docker, `HOST` is `0.0.0.0` inside the container |
| `ENGINE_KEY` | empty | Only for the Tweenly cloud. When set, `/v1` is off and the engine only takes chunks from job-service, over gRPC (`proto/engine.proto`). Needs `pip install ".[worker]"`; the Docker image has it |
| `GRPC_PORT` | `9000` | The gRPC port. Only used with `ENGINE_KEY` |

## How it works

It is ordinary math, written by us pixel by pixel in [Rust](https://www.rust-lang.org), with no learned weights. The same steps are written a second time for graphics cards, through WebGPU. Python starts everything, and FFmpeg only decodes the frames and encodes them back to video.

```mermaid
flowchart TB
    io_in["FFmpeg decode pipe → yuv420p frames"] --> pyr["Brightness + Gaussian pyramid<br/>(our own blur + downsample)"]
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
    blend --> io_out["FFmpeg encode pipe → video"]
```

All the math lives in `native/src/`. `app/motion/flow.py` connects it to Python.

| File | Hand-written piece |
| --- | --- |
| `simd.rs` | Eight numbers at a time (AVX2), or one by one on other processors. Both give exactly the same frames |
| `image.rs` | Brightness, gradients, Gaussian and box filters, 2x pyramid |
| `flow.rs` | Block matching, robust (Charbonnier-weighted) pyramidal Lucas–Kanade, candidate selection, PatchMatch-style propagation, median-of-9 sorting network |
| `between.rs` | Forward–backward consistency check (Sundaram et al.), flow projection to time t (Baker et al.) with a z-buffer and hole filling, occlusion-aware warp-and-blend with Catmull–Rom sampling |
| `engine.rs` | Puts it together: two frames in, the frames between them out |
| `gpu.rs`, `gpu.wgsl` | The same steps on a graphics card |
| `python.rs` | What Python can call |

Quality presets (`FLOW_PRESET`): `medium` (default, best), `fast`, `ultrafast`.

A video of N frames becomes exactly `(N − 1) × factor + 1` frames. The Tweenly cloud splits videos into chunks that overlap by one frame, so putting them together gives the same.

### Speed

Whole videos, with reading and saving, on a laptop (Intel i5-12450HX, NVIDIA RTX 3050 6 GB):

| Video | Factor | Version 1.1 | Processor | Graphics card |
| --- | --- | --- | --- | --- |
| 1280×720, 252 frames | 2 | 18 s | 4 s | **3 s** |
| 1280×720, 252 frames | 4 | 24 s | 6 s | **4 s** |
| 3840×2160, 180 frames | 2 | | 11 s | **10 s** |
| 3840×2160, 180 frames | 4 | | 19 s | **16 s** |

Most of the time that is left is saving the video, which the processor always does.

## Working on the engine

You need [Rust](https://rustup.rs). Run the second command again after every change in `native/`.

```sh
pip install -r requirements-dev.txt
pip install --no-deps -e .
python -m pytest -q
python -m benchmark.run --methods tweenly
```

The code is in `app/`, and is called `tweenly` once it is installed:

| Folder | |
| --- | --- |
| `app/` | The command (`cli.py`) and the settings (`config.py`) |
| `app/api/` | The local API, and the door for the Tweenly cloud |
| `app/processing/` | From a video file to a smoother one: reading, splitting the work, saving |
| `app/motion/` | Connects Python to the math |
| `native/` | The math, in Rust |

A change to the math has to keep or raise the benchmark score; GitHub checks that on every push.

Every push to `main` becomes a [release](https://github.com/Compile-Machines/tweenly-engine/releases) once all checks pass, with packages for Windows and Linux, and for Mac when GitHub had a free Mac in time. GitHub picks the next number: `v1.2.0` becomes `v1.2.1`. For a bigger step, put `[minor]` or `[major]` in a commit message.

## Licence

[Apache-2.0](LICENSE). Copyright 2026 Jiano Freo. You can use it in your own products, also commercial and closed ones.
