"""Measure scene loading, rendering, streaming and tiled export from a checkout."""

import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import skytwin
from skytwin.export import main as export


def main():
    """Use identical scene indices in each trial and report median wall times."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", default="examples/two-streaks.json")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.frames, args.workers, args.repeat) <= 0:
        parser.error("frames, workers and repeat must be positive")

    def median(operation):
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            operation()
            times.append(time.perf_counter() - start)
        return statistics.median(times)

    sim = skytwin.Simulator(args.scene)
    sim.render(0)

    def render():
        for k in range(args.frames):
            sim.render(k)

    def stream():
        for _ in sim.stream(count=args.frames, workers=args.workers):
            pass

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)

        def dataset():
            out = tempfile.mkdtemp(dir=folder)
            status = export(
                [
                    args.scene,
                    out,
                    "--frames",
                    str(args.frames),
                    "--workers",
                    str(args.workers),
                    "--format",
                    "coco",
                    "--format",
                    "yolo",
                    "--tile",
                    "640",
                ]
            )
            if status:
                raise SystemExit(status)

        print(
            json.dumps(
                {
                    **vars(args),
                    "platform": platform.platform(),
                    "skytwin": skytwin.__version__,
                    "load_seconds": median(lambda: skytwin.Simulator(args.scene)),
                    "render_fps": args.frames / median(render),
                    "stream_fps": args.frames / median(stream),
                    "export_fps": args.frames / median(dataset),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
