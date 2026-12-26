"""Web text streamed from Hugging Face: security-focused web pages and general educational English.

- Primus-FineWeb (Trend Micro): FineWeb pages classified as cybersecurity-related, collected in full
  (~3.4M pages). Gated: accept the terms on the dataset page, then provide a token through `HF_TOKEN`
  (e.g. in `.env.dev`, which the Makefile loads) or `hf auth login`.
- FineWeb-Edu (sample-10BT): high-quality educational English, so the model learns fluent
  general language and not only security jargon. Huge, so collection stops after `max_bytes`.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from nanolm.data.document import Document
from nanolm.data.fetch import DOWNLOAD_DIR

PRIMUS_REPO = "trendmicro-ailab/Primus-FineWeb"
DOWNLOAD_WORKERS = 16


def _stream(source: str, repo: str, config: str | None, max_bytes: int, license: str) -> Iterator[Document]:
    """Stream rows from a Hugging Face dataset until `max_bytes` of UTF-8 text have been yielded."""
    from datasets import (
        load_dataset,
    )  # imported lazily: heavy, and only needed for web sources

    total = 0
    for row in load_dataset(repo, name=config, split="train", streaming=True):
        text = row["text"]
        yield Document(source, text, row.get("url", ""), license, {"dataset": repo})
        total += len(text.encode("utf-8"))
        if total >= max_bytes:
            return


def primus(max_bytes: int | None = None) -> Iterator[Document]:
    """Yield every Primus-FineWeb page (or stop after `max_bytes` of text).

    The dataset is 1,599 gzipped JSONL files (4.4 GB). They are downloaded into the download cache instead
    of streamed, so an interrupted run resumes from the files it already has. Downloads run
    `DOWNLOAD_WORKERS` at a time ahead of the reader (most files are ~1.5 MB, so per-request latency, not
    bandwidth, is the bottleneck: 16 threads measured 5.9x faster than one); `pool.map` still returns
    them in file order, so the output is identical to a sequential run. Rows carry the page in `content`
    (not `text`) plus `url` and a crawl date in `time`.
    """
    from huggingface_hub import HfApi, hf_hub_download  # lazy, like `datasets` above

    files = sorted(f for f in HfApi().list_repo_files(PRIMUS_REPO, repo_type="dataset") if f.endswith(".jsonl.gz"))
    download = partial(
        hf_hub_download,
        PRIMUS_REPO,
        repo_type="dataset",
        local_dir=DOWNLOAD_DIR / "primus",
    )
    pool = ThreadPoolExecutor(DOWNLOAD_WORKERS)
    try:
        total = 0
        for path in pool.map(download, files):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    meta = {"dataset": PRIMUS_REPO, "date": row["time"]}
                    yield Document("primus", row["content"], row["url"], "ODC-By 1.0", meta)
                    total += len(row["content"].encode("utf-8"))
                    if max_bytes and total >= max_bytes:
                        return
    finally:
        pool.shutdown(cancel_futures=True)  # a capped run must not wait for the remaining downloads


def fineweb_edu(max_bytes: int = 600_000_000) -> Iterator[Document]:
    """Yield general educational English from FineWeb-Edu sample-10BT (default ~600 MB of text)."""
    yield from _stream(
        "fineweb_edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        max_bytes,
        "ODC-By 1.0",
    )
