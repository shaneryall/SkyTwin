"""Compare two release builds on identical TLE batches and sequences."""

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def run(binary: Path, root: Path, mode: str) -> tuple[float, dict[str, str]]:
    """Time only the program, then compare each output and check the provenance hashes."""
    base = root / mode
    start = time.perf_counter()
    subprocess.run(
        [binary, root / f"{mode}.json", base.with_suffix(".fits"), "--jobs", "1"]
        if mode == "batch"
        else [binary, root / f"{mode}.json", base.with_suffix(".fits")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    elapsed = time.perf_counter() - start
    files = {}
    record = json.loads(base.with_suffix(".provenance.json").read_text())
    for item in record.pop("outputs"):
        path = Path(item["path"])
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"provenance mismatch for {path.name}")
        if path.suffix == ".fits":
            # Only the CREATOR card differs between releases. Keep all other cards and pixels.
            marker = f"CREATOR = 'Skytwin {record['skytwin_version']}'".encode()
            pos = data.index(marker)
            if pos % 80:
                raise ValueError("misaligned FITS creator card")
            digest = hashlib.sha256(data[:pos] + data[pos + 80 :]).hexdigest()
        files[path.name] = digest
    for key in ("started_utc", "finished_utc", "skytwin_version"):
        record.pop(key)
    record["command"] = record["command"][1:]
    files["provenance"] = json.dumps(record, sort_keys=True)
    return elapsed, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    print(platform.platform(), platform.processor())
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        scene = json.loads(Path("examples/leo-stares-geo.json").read_text())
        scene["scene"].pop("catalog")
        scene["camera"].update(width=64, height=64, exposure_s=1.0)
        tle = root / "targets.tle"
        tle.write_text(Path("examples/targets.tle").read_text() * 20)
        scene["scene"]["target_file"]["path"] = str(tle)
        for mode in ("batch", "sequence"):
            settings = {"frames": 12}
            if mode == "sequence":
                settings["cadence_s"] = 2
            (root / f"{mode}.json").write_text(json.dumps({**scene, mode: settings}))
            times: list[list[float]] = [[], []]
            reference = None
            for trial in range(args.repeat + 1):
                for index in (0, 1) if trial % 2 == 0 else (1, 0):
                    elapsed, files = run(
                        (args.before, args.after)[index].resolve(), root, mode
                    )
                    if reference is None:
                        reference = files
                    if reference != files:
                        changed = sorted(
                            k
                            for k in reference.keys() | files.keys()
                            if files.get(k) != reference.get(k)
                        )
                        raise ValueError(f"{mode} outputs differ: {changed}")
                    if trial:
                        times[index].append(elapsed)
            print(
                mode,
                len(files),
                "records identical, median seconds",
                *map(statistics.median, times),
            )


if __name__ == "__main__":
    main()
