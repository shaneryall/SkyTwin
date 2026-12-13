"""Check the release inventory with small stand-ins for the downloaded files."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from assets import TARGETS, VERSION, checksum, notes


class Inventory(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / f"skytwin-{VERSION}.tar.gz"
        self.source.write_bytes(b"sdist")
        for target in TARGETS:
            if target.startswith("windows"):
                self.write_zip(f"skytwin-{VERSION}-{target}.zip")
            else:
                (self.root / f"skytwin-{VERSION}-{target}.tar.gz").write_bytes(b"cli")
        for platform in (
            "manylinux_2_28_x86_64",
            "manylinux_2_28_aarch64",
            "macosx_11_0_universal2",
            "win_amd64",
        ):
            self.write_zip(f"skytwin-{VERSION}-cp310-abi3-{platform}.whl")

    def write_zip(self, name: str) -> None:
        with zipfile.ZipFile(self.root / name, "w") as z:
            z.writestr("test", "ok")

    def test_complete(self) -> None:
        checksum(self.root)
        lines = (self.root / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(lines), 10)
        self.assertEqual(
            [line[66:] for line in lines],
            sorted(p.name for p in self.root.glob("skytwin-*")),
        )

    def test_compressed_platform_tags(self) -> None:
        for before, after in (
            (
                "macosx_11_0_universal2",
                "macosx_10_12_universal2.macosx_10_12_x86_64.macosx_11_0_arm64",
            ),
            ("manylinux_2_28_x86_64", "manylinux2014_x86_64.manylinux_2_17_x86_64"),
            ("manylinux_2_28_aarch64", "manylinux2014_aarch64.manylinux_2_17_aarch64"),
        ):
            wheel = next(self.root.glob(f"*{before}.whl"))
            wheel.rename(wheel.with_name(wheel.name.replace(before, after)))
        checksum(self.root)
        self.assertEqual(len((self.root / "SHA256SUMS").read_text().splitlines()), 10)

    def test_single_arch_mac(self) -> None:
        wheel = next(self.root.glob("*universal2.whl"))
        wheel.rename(wheel.with_name(wheel.name.replace("universal2", "arm64")))
        with self.assertRaises(ValueError):
            checksum(self.root)

    def test_wrong_platform(self) -> None:
        next(self.root.glob("*win_amd64.whl")).rename(self.root / "other.whl")
        with self.assertRaises(ValueError):
            checksum(self.root)

    def test_extra_file(self) -> None:
        (self.root / ".extra").write_text("extra")
        with self.assertRaises(ValueError):
            checksum(self.root)

    def test_empty_source(self) -> None:
        self.source.write_bytes(b"")
        with self.assertRaises(ValueError):
            checksum(self.root)

    def test_missing_binary(self) -> None:
        next(self.root.glob("*linux-arm64.tar.gz")).unlink()
        with self.assertRaises(ValueError):
            checksum(self.root)

    def test_release_notes(self) -> None:
        self.assertNotIn("## [", notes())
        self.assertIn("```bash", notes())
