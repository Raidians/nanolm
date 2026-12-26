"""Cached downloads: every source file is fetched once into `data/raw/downloads/`."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")
DOWNLOAD_DIR = DATA_DIR / "raw" / "downloads"


def fetch(url: str, filename: str, quiet: bool = False, timeout: float = 120) -> Path:
    """Download `url` to `DOWNLOAD_DIR/filename` unless it is already there; return the path.

    Writes to a temp file first, so an interrupted download is never mistaken for a cached one.
    `quiet` silences the per-file message (crawls fetch thousands of pages); `timeout` (seconds) stops
    one stalled connection from hanging a whole run.
    """
    path = DOWNLOAD_DIR / filename
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"  downloading {url}")
    tmp = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "nanolm-data/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)
    tmp.replace(path)
    return path
