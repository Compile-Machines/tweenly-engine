"""Make a video smoother.

    tweenly input.mp4 output.mp4 --factor 4
    tweenly serve                             start the local API on http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction

from . import __version__
from .processing.ffmpeg_io import parse_preprocess
from .processing.video import VideoError, probe, process_video


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["serve"]:
        from .api.server import main as serve
        return serve()

    parser = argparse.ArgumentParser(prog="tweenly", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--factor", type=int, default=2, choices=range(2, 9), help="2 to 8 times the frames (default 2)")
    parser.add_argument("--mode", choices=["flow", "blend"], default="flow", help="follow the motion (default), or a fast cross-fade")
    parser.add_argument("--preprocess", default="", help="comma-separated: denoise,deband,sharpen")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default=None, help="where the math runs (default auto: a graphics card if there is a fast one)")
    parser.add_argument("--workers", type=int, default=None, help="frames calculated at the same time (default: half the CPU cores)")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    started = time.monotonic()
    show = sys.stderr.isatty()
    try:
        parse_preprocess(args.preprocess)
        info = probe(args.input)
        process_video(args.input, args.output, info, args.factor, args.mode, args.preprocess, args.workers, args.device,
                      progress=(lambda p: print(f"\r{p:4.0%}", end="", file=sys.stderr, flush=True)) if show else None)
    except (VideoError, ValueError) as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    fps = float(Fraction(info.fps))
    print(f"{'' if not show else chr(13)}{args.output}: {fps:g} to {fps * args.factor:g} fps in {time.monotonic() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
