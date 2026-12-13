"""Exercise the calibration readers on small local inputs without loading a camera archive."""

import csv
import sys
import tempfile
from pathlib import Path

import atheris

with atheris.instrument_imports(include=["skytwin_calibrate"]):
    from skytwin_calibrate import ephemeris, headers, score

from astropy.io.fits import Header


def exercise(data: bytes, folder: Path) -> None:
    """Exercise CSV, JSON, ephemeris and FITS card parsing without allocating an image."""
    if not data or len(data) > 16384:
        return
    kind = data[0] % 4
    try:
        if kind == 0:
            header = Header.fromstring(data[1:].decode("ascii"), sep="\n")
            headers.infer([header])
        elif kind == 1:
            ephemeris._horizons_rows(data[1:].decode())
        else:
            path = folder / ("sources.csv" if kind == 2 else "sources.json")
            path.write_bytes(data[1:])
            score.load_sources(path)
    except (
        ValueError,
        UnicodeError,
        csv.Error,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        RecursionError,
    ):
        # Invalid encodings, missing fields and non-numeric columns are rejected inputs.
        return


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        atheris.Setup(sys.argv, lambda data: exercise(data, Path(work)))
        atheris.Fuzz()
