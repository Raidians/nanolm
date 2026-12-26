"""Collect raw documents from every source into `data/raw/<source>.jsonl.gz`.

    uv run python -m nanolm.data.collect                      # all sources
    uv run python -m nanolm.data.collect --sources cve,sigma  # a subset
    uv run python -m nanolm.data.collect --sources fineweb_edu --max-mb 50
    uv run python -m nanolm.data.collect --sources extra      # held-out sources (EXTRA_SOURCES)

A source whose output already exists is skipped unless --force is given.
"""

from __future__ import annotations

import argparse
import time

from nanolm.data.document import write_jsonl
from nanolm.data.fetch import DATA_DIR
from nanolm.data.sources import EXTRA_SOURCES, SOURCES, WEB_SOURCES

RAW_DIR = DATA_DIR / "raw"


def main() -> None:
    """Parse arguments and run each requested collector; a failing source does not stop the rest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--sources",
        default="all",
        help=f"'all' (the training mix), 'extra' (held out: {list(EXTRA_SOURCES)}), or comma-separated names",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        help="text budget per web source (MB); default per source",
    )
    parser.add_argument("--force", action="store_true", help="re-collect even if the output exists")
    args = parser.parse_args()

    collectors = SOURCES | EXTRA_SOURCES
    groups = {"all": list(SOURCES), "extra": list(EXTRA_SOURCES)}
    names = groups.get(args.sources) or args.sources.split(",")
    for name in names:
        out = RAW_DIR / f"{name}.jsonl.gz"
        if out.exists() and not args.force:
            print(f"[{name}] exists, skipping ({out})", flush=True)
            continue
        kwargs = {"max_bytes": int(args.max_mb * 1e6)} if args.max_mb and name in WEB_SOURCES else {}
        start = time.time()
        try:
            n = write_jsonl(collectors[name](**kwargs), out)
        except Exception as e:  # e.g. gated dataset without login: report and continue
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        print(
            f"[{name}] {n:,} documents in {time.time() - start:.0f}s -> {out}",
            flush=True,
        )


if __name__ == "__main__":
    main()
