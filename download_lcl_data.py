"""
Download and unpack the UK Power Networks LCL smart-meter data.

This helper script fetches the official partitioned LCL ZIP archive
from the London DataStore and extracts the ``LCL-June2015v2_*.csv``
files into a local ``lcl_data/`` directory, matching the layout
expected by ``jepa_smartmeter.py`` and related scripts.

Usage (from repo root):

  python download_lcl_data.py

You may need a working internet connection and sufficient disk space
for the ZIP and extracted CSVs.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Optional

import urllib.request


LCL_ZIP_URL = (
    "https://data.london.gov.uk/download/vqm0d/"
    "04feba67-f1a3-4563-98d0-f3071e3d56d1/Partitioned%20LCL%20Data.zip"
)


def download_to_memory(url: str) -> bytes:
    """
    Download a file from ``url`` and return its contents as bytes.
    """
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def ensure_lcl_data(
    url: str = LCL_ZIP_URL,
    out_dir: str | Path = "lcl_data",
    zip_cache: Optional[str | Path] = None,
) -> None:
    """
    Ensure that the ``lcl_data/`` directory exists and contains
    ``LCL-June2015v2_*.csv`` files by downloading and unpacking the
    official partitioned LCL ZIP archive.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Quick check: if CSVs are already present, do nothing.
    existing = sorted(out_path.glob("LCL-June2015v2_*.csv"))
    if existing:
        print(f"Found {len(existing)} existing LCL CSVs in {out_path}, nothing to do.")
        return

    if zip_cache is None:
        zip_cache = Path("Partitioned_LCL_Data.zip")
    zip_cache = Path(zip_cache)

    if zip_cache.exists():
        print(f"Using cached ZIP at {zip_cache}")
        data = zip_cache.read_bytes()
    else:
        print(f"Downloading LCL ZIP from {url} ...")
        data = download_to_memory(url)
        zip_cache.write_bytes(data)
        print(f"Saved ZIP to {zip_cache} ({len(data) / 1e6:.2f} MB).")

    print(f"Extracting LCL CSVs into {out_path} ...")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.infolist():
            name = member.filename
            base = os.path.basename(name)
            if base.startswith("LCL-June2015v2_") and base.endswith(".csv"):
                target = out_path / base
                if target.exists():
                    continue
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())

    found = sorted(out_path.glob("LCL-June2015v2_*.csv"))
    print(f"Done. Extracted {len(found)} CSVs into {out_path}.")


if __name__ == "__main__":
    ensure_lcl_data()

