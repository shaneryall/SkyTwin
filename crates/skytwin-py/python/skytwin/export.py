"""Write a training set: images with YOLO, YOLO-OBB or COCO labels.

    skytwin-export scene.json out/ --frames 5000 --format yolo --format coco --tile 640

Layout, as Ultralytics and COCO tools expect it::

    out/images/{train,val}/000123.png              000123_04.png for tile 4
    out/labels/{train,val}/000123.txt              YOLO or YOLO-OBB
    out/data.yaml                                  Ultralytics dataset file
    out/annotations/instances_{train,val}.json     COCO; file names relative to images/<split>/
    out/skytwin.json                               what was rendered, with which options

Frame k is the scene's frame k (seed + k), so the set can be rebuilt or
extended exactly. The last ``--val`` share of the frames (rounded up) is
the validation split, and every tile of a frame stays in its frame's split.
Images are the delivered pixels through :func:`skytwin.labels.stretch`
(8-bit, noise-normalised asinh) or, with ``--image raw16``, as delivered in
16 bits. Labels are those of :mod:`skytwin.labels`: objects at or above
``--min-snr`` (matched-filter signal-to-noise) inside each tile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import TypedDict

from . import Simulator, __version__
from . import labels as lab

__all__ = ["main"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="skytwin-export",
        description="Render frames of a Skytwin scene into a YOLO or COCO training set.",
    )
    p.add_argument("scene", help="scene file (JSON)")
    p.add_argument("out", help="output folder")
    p.add_argument("--frames", type=int, help="frames to render (default: the scene's batch.frames, else 1)")
    p.add_argument("--start", type=int, default=0, help="first frame index (default 0)")
    p.add_argument("--seed", type=int, help="replace the scene's seed")
    p.add_argument(
        "--format",
        action="append",
        choices=["yolo", "yolo-obb", "coco"],
        help="label format, repeatable (default yolo); yolo and yolo-obb share labels/, so pick one",
    )
    p.add_argument(
        "--classes",
        default="star,satellite",
        help="kinds to label, separated by commas: star, satellite or star,satellite (default)",
    )
    p.add_argument("--by-form", action="store_true", help="split each kind into _point and _streak classes")
    p.add_argument("--min-snr", type=float, default=5.0, help="least matched-filter signal-to-noise (default 5)")
    p.add_argument("--min-visible", type=float, default=0.5, help="least share of a point's box in a tile (0.5)")
    p.add_argument("--min-radius", type=float, help="least box half-width before the half pixel, px (default FWHM)")
    p.add_argument("--streak-px", type=float, help="least span of a streak's path, px (default 2 × FWHM)")
    p.add_argument("--tile", type=int, help="cut frames into tiles of this many pixels")
    p.add_argument("--overlap", type=int, default=0, help="least overlap between tiles, px (default 0)")
    p.add_argument("--val", type=float, default=0.1, help="share of frames for validation (default 0.1)")
    p.add_argument("--image", choices=["asinh", "raw16"], default="asinh", help="image encoding (default asinh)")
    p.add_argument("--workers", type=int, help="render threads (default: every core)")
    p.add_argument("--keep-truth", action="store_true", help="also write each frame's truth to truth/")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an earlier export in the output folder (its images, labels, annotations and truth)",
    )
    return p


def _yaml(out: Path, names: list[str], has_val: bool) -> str:
    """Ultralytics dataset file."""
    lines = [
        "# Skytwin training set; see skytwin.json",
        f"path: {out.resolve()}",
        "train: images/train",
        f"val: images/{'val' if has_val else 'train'}",
        "names:",
        *(f"  {k}: {n}" for k, n in enumerate(names)),
    ]
    return "\n".join(lines) + "\n"


def val_count(count: int, val: float) -> int:
    """Frames held out for validation: a `val` share of `count`, rounded up, but never all of them.

    The training split keeps at least one frame, so a one-frame export is all training data.
    """
    return min(math.ceil(val * count), max(count - 1, 0))


def _inputs(scene_path: Path) -> dict[str, str]:
    """SHA-256 of the scene and its file inputs. UCAC4 is a directory."""
    cfg = json.loads(scene_path.read_bytes())
    scene = cfg.get("scene", {})
    catalog = scene.get("catalog") or {}
    paths = [scene_path]
    if isinstance(cfg.get("instrument"), str):
        paths.append(Path(cfg["instrument"]))
    if scene.get("target_file"):
        paths.append(Path(scene["target_file"]["path"]))
    csv = (catalog.get("csv") or {}).get("path") or catalog.get("path")
    if csv and Path(csv).is_file():
        paths.append(Path(csv))
    result = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        result[str(path)] = digest.hexdigest()
    return result


_OUTPUTS = ("images", "labels", "annotations", "truth", "data.yaml", "skytwin.json")


def _check_destination(out: Path, overwrite: bool) -> None:
    """Allow replacing a previous export, preserving unrelated files in its root."""
    existing = [out / name for name in _OUTPUTS if (out / name).exists() or (out / name).is_symlink()]
    if not existing:
        return
    if not overwrite:
        raise ValueError(f"{out} holds an earlier export, pass --overwrite to replace it or choose another folder")
    manifest = out / "skytwin.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"{out} already contains dataset files without a Skytwin manifest")
    previous = json.loads(manifest.read_text())
    if not isinstance(previous, dict) or not {"skytwin_version", "frames", "formats", "counts"} <= previous.keys():
        raise ValueError(f"{out} already contains dataset files without a Skytwin manifest")
    frames = previous["frames"]
    if not isinstance(frames, dict) or any(type(frames.get(k)) is not int for k in ("start", "count")):
        raise ValueError(f"invalid frame range in {manifest}")
    indices = range(frames["start"], frames["start"] + frames["count"])
    allowed = re.compile(
        r"images/(train|val)/[0-9]{6,}(_[0-9]{2,})?\.png|labels/(train|val)/[0-9]{6,}(_[0-9]{2,})?\.txt"
        r"|truth/[0-9]{6,}\.truth\.json|annotations/instances_(train|val)\.json|data\.yaml|skytwin\.json"
    )
    for root in existing:
        if root.is_symlink():
            raise ValueError(f"refusing to replace symlink {root}")
        if root.is_dir() != (root.name in {"images", "labels", "truth", "annotations"}):
            raise ValueError(f"unexpected file type at {root}")
        for path in root.rglob("*") if root.is_dir() else [root]:
            rel = path.relative_to(out).as_posix()
            frame = re.match(r"[0-9]+", path.name)
            if frame and int(frame[0]) not in indices:
                raise ValueError(f"{path} is outside the previous export, choose a separate output folder")
            if path.is_symlink() or not (
                (path.is_dir() and re.fullmatch(r"(images|labels)/(train|val)", rel))
                or (path.is_file() and allowed.fullmatch(rel))
            ):
                raise ValueError(f"unexpected export file {path}, choose a separate output folder")


def _publish(stage: Path, out: Path, overwrite: bool) -> None:
    """Swap completed outputs into place, restoring the prior set if a rename fails.

    The backup lives outside the staging folder so a failed rollback preserves it.
    The manifest moves out first and comes back last.
    """
    backup = out / ".skytwin-backup"
    backup.mkdir()
    moved, published = [], []
    try:
        _check_destination(out, overwrite)
        for name in reversed(_OUTPUTS):
            if (out / name).exists():
                (out / name).rename(backup / name)
                moved.append(name)
        for name in _OUTPUTS:
            if (stage / name).exists():
                (stage / name).rename(out / name)
                published.append(name)
    except BaseException:
        for name in reversed(published):
            (out / name).rename(stage / name)
        for name in reversed(moved):
            (backup / name).rename(out / name)
        backup.rmdir()
        raise
    shutil.rmtree(backup)


class _Coco:
    """Stream image records directly and spool annotations until the image list closes."""

    def __init__(self, stack: ExitStack, path: Path, names: list[str]) -> None:
        self.output = stack.enter_context(path.open("w"))
        self.annotations = stack.enter_context((path.parent.parent / path.stem).open("w+"))
        self.names = names
        self.n_images = self.n_annotations = 0
        self.output.write('{"images":[')

    def add(self, image: dict[str, object], boxes: list[lab.Box]) -> None:
        if self.n_images:
            self.output.write(",")
        self.n_images += 1
        self.output.write(json.dumps({"id": self.n_images, **image}))
        for a in lab.coco_annotations(boxes, self.names, self.n_images, self.n_annotations + 1):
            if self.n_annotations:
                self.annotations.write(",")
            self.annotations.write(json.dumps(a))
            self.n_annotations += 1

    def finish(self) -> None:
        categories = [{"id": k + 1, "name": n, "supercategory": n.split("_")[0]} for k, n in enumerate(self.names)]
        self.output.write('],"annotations":[')
        self.annotations.seek(0)
        shutil.copyfileobj(self.annotations, self.output)
        self.output.write('],"categories":' + json.dumps(categories) + "}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    args = _parser().parse_args(argv)
    formats = set(args.format or ["yolo"])
    if {"yolo", "yolo-obb"} <= formats:
        print("skytwin-export: yolo and yolo-obb both write labels/; choose one", file=sys.stderr)
        return 2
    kinds = [k.strip() for k in args.classes.split(",") if k.strip()]
    if not kinds or any(k not in lab.CLASSES for k in kinds):
        print(f"skytwin-export: --classes takes {', '.join(lab.CLASSES)}", file=sys.stderr)
        return 2
    if not 0.0 <= args.val < 1.0:
        print("skytwin-export: --val must be at least 0 and below 1", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        if args.start < 0 or (args.workers is not None and args.workers < 1):
            raise ValueError("--start must be nonnegative and --workers positive")
        lab.validate_tiling(args.tile, args.overlap)
        if not 0 <= args.min_visible <= 1:
            raise ValueError("--min-visible must be between zero and one")
        for v in (args.min_snr, args.min_radius, args.streak_px):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError("SNR, radius and streak thresholds must be finite and nonnegative")
        _check_destination(out, args.overwrite)
        sim = Simulator(args.scene, seed=args.seed)
        count = args.frames if args.frames is not None else max(0, len(sim) - args.start)
        if count < 0 or args.start + count > (1 << 64) - 1:
            raise ValueError("--frames must be nonnegative and the frame range must fit in 64 bits")
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out, prefix=".skytwin-") as work:
            stage = Path(work)
            _render(args, sim, count, formats, lab.class_names(args.by_form, kinds), stage)
            _publish(stage, out, args.overwrite)
    except (ValueError, OSError, OverflowError) as exc:
        print(f"skytwin-export: {exc}", file=sys.stderr)
        return 2
    return 0


class _Counts(TypedDict):
    frames: int
    images: int
    objects: dict[str, int]


def _render(
    args: argparse.Namespace, sim: Simulator, count: int, formats: set[str], names: list[str], out: Path
) -> None:
    """Write a complete dataset to a private staging directory."""
    inputs = _inputs(Path(args.scene))
    seed = sim.seed
    n_val = val_count(count, args.val)
    first_val = args.start + count - n_val
    splits = ["train", "val"] if n_val else ["train"]
    yolo = formats & {"yolo", "yolo-obb"}
    for s in splits:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        if yolo:
            (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    if "coco" in formats:
        (out / "annotations").mkdir(parents=True, exist_ok=True)
    if args.keep_truth:
        (out / "truth").mkdir(parents=True, exist_ok=True)
    tally: dict[str, _Counts] = {s: {"frames": 0, "images": 0, "objects": dict.fromkeys(names, 0)} for s in splits}
    writes: list[Future[None]] = []

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as pool:
        coco = {}
        if "coco" in formats:
            coco = {s: _Coco(stack, out / "annotations" / f"instances_{s}.json", names) for s in splits}
        for f in sim.stream(args.start, count, workers=args.workers):
            split = "val" if f.index >= first_val else "train"
            img = lab.stretch(f.image) if args.image == "asinh" else lab.raw16(f.image)
            h, w = img.shape
            objs = lab.objects(f.truth, min_radius_px=args.min_radius, streak_px=args.streak_px)
            frame_tiles = lab.tiles(w, h, args.tile, args.overlap)
            tally[split]["frames"] += 1
            for t, tile in enumerate(frame_tiles):
                stem = f"{f.index:06d}" if len(frame_tiles) == 1 else f"{f.index:06d}_{t:02d}"
                x0, y0, tw, th = tile
                bxs = lab.boxes(objs, tile, (w, h), min_snr=args.min_snr, min_visible=args.min_visible)
                crop = img[y0 : y0 + th, x0 : x0 + tw].copy()
                writes.append(pool.submit(lab.write_png, out / "images" / split / f"{stem}.png", crop))
                if len(writes) >= 64:
                    for job in writes:
                        job.result()
                    writes.clear()
                if yolo:
                    to_lines = lab.yolo_lines if "yolo" in formats else lab.yolo_obb_lines
                    lines = to_lines(bxs, names, (tw, th))
                    text = "\n".join(lines) + ("\n" if lines else "")
                    (out / "labels" / split / f"{stem}.txt").write_text(text)
                if "coco" in formats:
                    coco[split].add(
                        {
                            "file_name": f"{stem}.png",
                            "width": tw,
                            "height": th,
                            "skytwin": {"frame": f.index, "seed": f.seed, "tile": [x0, y0]},
                        },
                        bxs,
                    )
                tally[split]["images"] += 1
                for b in bxs:
                    for key in (b.obj.name, b.obj.kind):
                        if key in tally[split]["objects"]:
                            tally[split]["objects"][key] += 1
            if args.keep_truth:
                (out / "truth" / f"{f.index:06d}.truth.json").write_text(json.dumps(f.truth))
            done = f.index - args.start + 1
            if done % 100 == 0 or done == count:
                print(f"{done}/{count} frames", file=sys.stderr)
        for job in writes:
            job.result()
        for writer in coco.values():
            writer.finish()

    if yolo:
        (out / "data.yaml").write_text(_yaml(Path(args.out), names, bool(n_val)))
    manifest = {
        "skytwin_version": __version__,
        "scene": str(args.scene),
        "seed": args.seed,
        "effective_seed": seed,
        "input_sha256": inputs,
        "frames": {"start": args.start, "count": count, "first_val": first_val if n_val else None},
        "formats": sorted(formats),
        "classes": names,
        "options": {
            "min_snr": args.min_snr,
            "min_visible": args.min_visible,
            "min_radius_px": args.min_radius,
            "streak_px": args.streak_px,
            "tile": args.tile,
            "overlap": args.overlap,
            "image": args.image,
        },
        "counts": tally,
    }
    (out / "skytwin.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
