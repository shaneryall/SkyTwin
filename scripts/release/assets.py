"""Build portable CLI archives and check a complete GitHub release directory."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"][
    "version"
]
TARGETS = (
    "linux-x86_64",
    "linux-arm64",
    "macos-arm64",
    "macos-x86_64",
    "windows-x86_64",
)
# Maturin can append individual architecture tags after the universal2 tag.
WHEELS = (
    r"manylinux[0-9_]+x86_64(?:\.manylinux[0-9_]+x86_64)*",
    r"manylinux[0-9_]+aarch64(?:\.manylinux[0-9_]+aarch64)*",
    r"macosx_[0-9_]+universal2(?:\.macosx_[0-9_]+(?:x86_64|arm64))*",
    "win_amd64",
)


def archive(target: str, dist: Path) -> None:
    """Include the target executable, licences, documentation and CycloneDX inventory."""
    name = f"skytwin-{VERSION}-{target}"
    exe = "skytwin.exe" if target.startswith("windows") else "skytwin"
    bom = ROOT / "crates/skytwin-cli/skytwin_bin.cdx.json"
    content = bom.read_text(encoding="utf-8")
    # The generated identifiers contain the build directory. Change references and definitions together.
    content = re.sub(
        r'path\+file:[^"]*/crates/(skytwin-(?:cli|core))#', r"pkg:cargo/\1@", content
    )
    if (
        "path+file:" in content
        or json.loads(content)["metadata"]["component"]["version"] != VERSION
    ):
        raise ValueError("Unexpected workspace identifiers or version in the inventory")
    dist.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / name
        folder.mkdir()
        shutil.copy2(ROOT / "target/release" / exe, folder)
        # Include the linked guides and data, never local files beside the examples.
        tracked = subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "LICENSE",
                "README.md",
                "CHANGELOG.md",
                "CITATION.cff",
                "CONTRIBUTING.md",
                "RELEASING.md",
                "CODE_OF_CONDUCT.md",
                "SECURITY.md",
                "THIRD-PARTY-LICENSES.md",
                "crates/skytwin-py/THIRD-PARTY-LICENSES.txt",
                "docs",
                "examples",
                "profiles",
                "tools/calibrate/examples",
                "scripts/make_readme_figures.py",
            ],
            cwd=ROOT,
        )
        for path in tracked.decode("utf-8").rstrip("\0").split("\0"):
            source = ROOT / path
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Unexpected archive input {path}")
            (folder / path).parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(source, folder / path)
        (folder / "skytwin.cdx.json").write_text(content, encoding="utf-8")
        shutil.make_archive(
            str(dist / name), "zip" if exe.endswith(".exe") else "gztar", tmp, name
        )


def notes() -> str:
    """Use the entry for this version without the following version or link definitions."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = f"## [{VERSION}] - "
    if text.count(heading) != 1:
        raise ValueError(f"Expected one changelog entry for {VERSION}")
    body = text.split(heading)[1].split("\n", 1)[1].split("\n## [")[0].strip()
    if not body:
        raise ValueError("Empty release notes")
    return body + "\n"


def checksum(dist: Path) -> None:
    """Require exactly one distribution per target and hash the downloaded files."""
    files = {p.name for p in dist.iterdir()}
    expected = {f"skytwin-{VERSION}.tar.gz"}
    for target in TARGETS:
        suffix = ".zip" if target.startswith("windows") else ".tar.gz"
        expected.add(f"skytwin-{VERSION}-{target}{suffix}")
    for tag in WHEELS:
        pattern = rf"skytwin-{re.escape(VERSION)}-cp310-abi3-{tag}\.whl"
        matches = [name for name in files if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise ValueError(f"Expected one wheel for {tag}, got {matches}")
        expected.update(matches)
    if expected != files:
        raise ValueError(f"Missing or unexpected files: {sorted(expected ^ files)}")
    lines = []
    for name in sorted(files):
        path = dist / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Invalid asset {name}")
        if path.suffix in (".whl", ".zip"):
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError(f"Corrupt asset {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {name}\n")
    (dist / "SHA256SUMS").write_text("".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=(*TARGETS, "checksums", "notes"))
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()
    if args.operation == "notes":
        print(notes(), end="")
    elif args.operation == "checksums":
        checksum(args.dist)
    else:
        archive(args.operation, args.dist)
