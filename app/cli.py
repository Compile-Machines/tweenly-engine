"""Make one video smoother from the command line.

    python -m app.cli input.mp4 output.mp4 --factor 4 [--mode flow|blend] [--preprocess denoise,sharpen]
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction

from app.ffmpeg_io import parse_preprocess
from app.video import VideoError, default_workers, probe, process_video


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--factor", type=int, default=2, choices=range(2, 9), help="2 to 8 times the frames (default 2)")
    parser.add_argument("--mode", choices=["flow", "blend"], default="flow")
    parser.add_argument("--preprocess", default="", help="comma-separated: denoise,deband,sharpen")
    parser.add_argument("--workers", type=int, default=default_workers(), help="parts processed at the same time (default: half the CPU cores)")
    parser.add_argument("--chunk-frames", type=int, default=None, help="source frames per part (default: 2 seconds)")
    args = parser.parse_args()

    started = time.monotonic()
    show = sys.stderr.isatty()
    try:
        parse_preprocess(args.preprocess)
        info = probe(args.input)
        process_video(args.input, args.output, info, args.factor, args.mode, args.preprocess, args.workers, args.chunk_frames,
                      progress=(lambda p: print(f"\r{p:4.0%}", end="", file=sys.stderr, flush=True)) if show else None)
    except (VideoError, ValueError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    fps = float(Fraction(info.fps))
    print(f"{'' if not show else chr(13)}{args.output}: {fps:g} to {fps * args.factor:g} fps in {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
