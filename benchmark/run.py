"""Hide every second frame of real clips, let the engine remake them, and compare with the real ones.

    python -m benchmark.run                          the engine, a cross-fade and FFmpeg
    python -m benchmark.run --methods tweenly        only the engine (tweenly-gpu: on the graphics card)
    python -m benchmark.run --speed                  one after the other, to measure the time

RIFE is only compared when RIFE_DIR points to it (see benchmark/README.md).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from benchmark.clips import CLIPS, fetch_all, read
from benchmark.methods import METHODS
from benchmark.metrics import psnr, ssim

FOLDER = Path(__file__).parent / "clips"


def score(method: str, path: Path) -> dict:
    frames = read(path)
    made = METHODS[method](frames[::2])
    real = frames[1::2]
    if len(made) != len(real):
        raise RuntimeError(f"{method} gave {len(made)} frames, expected {len(real)}")
    return {"psnr": mean(psnr(a, b) for a, b in zip(made, real)), "ssim": mean(ssim(a, b) for a, b in zip(made, real))}


def seconds_per_frame(method: str, path: Path) -> float:
    frames = read(path)[::2]
    METHODS[method](frames[:2])  # the first call loads things
    started = time.perf_counter()
    METHODS[method](frames)
    return (time.perf_counter() - started) / (len(frames) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", default=",".join(m for m in METHODS if m != "tweenly-gpu" and (m != "rife" or os.getenv("RIFE_DIR"))))
    parser.add_argument("--clips", default="", help="names, separated by commas (default: all)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--speed", action="store_true")
    parser.add_argument("--json", type=Path, help="also save the scores here")
    parser.add_argument("--at-least", type=float, help="fail when the average PSNR of the first method is lower")
    args = parser.parse_args()

    methods = args.methods.split(",")
    clips = [c for c in CLIPS if not args.clips or c.name in args.clips.split(",")]
    paths = fetch_all(clips, FOLDER)

    if args.speed:
        for method in methods:
            print(f"{method:12} {mean(seconds_per_frame(method, p) for p in paths[:2]):7.3f} seconds for one new 1280x720 frame", flush=True)
        return

    # These use the graphics card: one at a time
    with ProcessPoolExecutor(args.jobs) as pool, ProcessPoolExecutor(1) as single:
        waiting = {(m, c.name): (single if m in ("rife", "tweenly-gpu") else pool).submit(score, m, p) for m in methods for c, p in zip(clips, paths)}
        scores = {m: {c.name: waiting[m, c.name].result() for c in clips} for m in methods}
    for m in methods:
        scores[m]["average"] = {k: mean(scores[m][c.name][k] for c in clips) for k in ("psnr", "ssim")}

    print(f"{'PSNR / SSIM':14}" + "".join(f"{m:>16}" for m in methods))
    for name in [c.name for c in clips] + ["average"]:
        print(f"{name:14}" + "".join(f"{scores[m][name]['psnr']:8.2f} {scores[m][name]['ssim']:.4f} " for m in methods))
    if args.json:
        args.json.write_text(json.dumps(scores, indent=1) + "\n", encoding="utf-8")
    if args.at_least and scores[methods[0]]["average"]["psnr"] < args.at_least:
        raise SystemExit(f"Quality dropped: the average is below {args.at_least}")


if __name__ == "__main__":
    main()
