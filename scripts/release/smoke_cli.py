"""Unpack a locally built CLI archive in an empty directory and render its bundled scenes."""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    archive = sys.argv[1]
    shutil.unpack_archive(
        archive, tmp, **({} if archive.endswith(".zip") else {"filter": "data"})
    )
    (root,) = Path(tmp).iterdir()
    for page in root.rglob("*.md"):
        links = re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8"))
        for link in links:
            path = link.split("#", 1)[0]
            if path and ":" not in path and not (page.parent / path).exists():
                raise ValueError(f"Missing link target in {page.name}: {link}")
    binary = root / ("skytwin.exe" if sys.platform == "win32" else "skytwin")
    subprocess.run(
        [binary, "examples/two-streaks.json", "out/check.fits"], cwd=root, check=True
    )
    subprocess.run(
        [binary, "examples/dirty-frame.json", "out/profile.fits"], cwd=root, check=True
    )
    subprocess.run(
        [binary, "examples/track-rate.json", "out/track.fits"], cwd=root, check=True
    )
    for name in (
        "out/track.truth.json",
        "out/profile.truth.json",
        "out/check.fits",
        "out/check.truth.json",
        "skytwin.cdx.json",
        "LICENSE",
    ):
        if not (root / name).stat().st_size:
            raise ValueError(f"empty {name}")
