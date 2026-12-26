"""Clean, filter, deduplicate and split the raw corpus.

    uv run python -m nanolm.data.clean

Reads `data/raw/<source>.jsonl.gz` in `SOURCES` order and writes
`data/clean/{train,val}/<source>.jsonl.gz` plus `reports/data_stats.md`.

Steps per document:
1. normalise: Unicode NFC, `\\r\\n` -> `\\n`, strip trailing spaces, at most one blank line in a row,
   and runs of one punctuation character (dot leaders, `____` form blanks, `====` banners) capped at
   `MAX_PUNCT_RUN`. Leading indentation and letter runs (e.g. `AAAA...` overflow payloads) are kept.
2. filter: drop texts that are too short or mostly non-letters; for web sources also pages that
   are mostly repeated lines (menus, footers). Curated sources skip that check: code and YAML
   legitimately repeat lines such as `}` or `- attack.t1059`.
3. dedup: exact duplicates of a previously kept text (any source) are dropped.
4. split: ~0.5% of documents go to validation, chosen by hashing the text, so the split is stable
   across runs and the same text can never land in both splits.

Steps 1, 2 and the hashing run in worker processes on batches of raw lines; the parent does only
dedup (which must see documents in order) and writing, so the output equals a serial run's.
Per-source counts also go to `data/clean/stats.json`, which tokenizer training reads.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from nanolm.data.document import (
    JsonlWriter,
    parse_line,
    read_line_batches,
    text_id,
    to_line,
)
from nanolm.data.fetch import DATA_DIR
from nanolm.data.sources import SOURCES, WEB_SOURCES
from nanolm.parallel import imap_bounded

RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
STATS_PATH = Path("reports/data_stats.md")

MIN_CHARS = 50
MAX_PUNCT_RUN = 16  # long enough that separators stay recognisable, short enough to free junk tokens
# A run of one non-letter, non-space char. %-format keeps the regex {n} braces readable (an f-string needs {{{ }}}).
_PUNCT_RUN = re.compile(r"(([^\w\s]|_)\2{%d})\2+" % (MAX_PUNCT_RUN - 1))  # noqa: UP031
MIN_LETTER_RATIO = 0.25  # YAML and code still pass; base64 blobs and hex dumps do not
MAX_DUP_LINE_RATIO = 0.3  # boilerplate pages repeat the same lines (menus, footers)
VAL_EVERY = 200  # 1 in 200 documents -> 0.5% validation
BATCH_LINES = 2000  # documents per worker task


def normalize(text: str) -> str:
    """Normalise Unicode, whitespace and punctuation runs without touching indentation.

    Long runs of one punctuation character carry no more meaning than 16 of them, but left alone they
    earned ~17 tokenizer slots (e.g. 128 dots) from table-of-contents leaders in web pages.
    """
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _PUNCT_RUN.sub(r"\1", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def keep(text: str, web: bool = True) -> bool:
    """Quality filter: long enough, enough letters, and (web only) not dominated by repeated lines."""
    if len(text) < MIN_CHARS:
        return False
    if sum(c.isalpha() for c in text) / len(text) < MIN_LETTER_RATIO:
        return False
    if not web:
        return True
    lines = [line for line in text.split("\n") if line.strip()]
    duplicated = len(lines) - len(set(lines))
    return duplicated / max(len(lines), 1) <= MAX_DUP_LINE_RATIO


def split_of(doc_id: str) -> str:
    """Deterministic split from the content hash: 'val' for 1 in `VAL_EVERY` documents, else 'train'."""
    return "val" if int(doc_id[:8], 16) % VAL_EVERY == 0 else "train"


def clean_batch(
    job: tuple[list[str], bool],
) -> tuple[list[tuple[bytes, str, str, int]], int, str]:
    """Worker: parse, normalise, filter and hash a batch of raw JSON lines.

    Returns (kept, n_filtered, license). `kept` holds (dedup digest, split, output JSON line, text bytes)
    for each document that passed the filters. Dedup is left to the parent, which sees batches in order.
    """
    lines, web = job
    kept, filtered, license = [], 0, ""
    for line in lines:
        doc = parse_line(line)
        license = doc.license
        text = normalize(doc.text)
        if not keep(text, web=web):
            filtered += 1
            continue
        doc.text, doc.id = text, text_id(text)
        digest = bytes.fromhex(doc.id[:16])  # 8 bytes per doc: millions of docs fit in memory
        kept.append((digest, split_of(doc.id), to_line(doc), len(text.encode("utf-8"))))
    return kept, filtered, license


def clean_source(name: str, seen: set[bytes], pool: Pool) -> Counter:
    """Clean one source into train/val files, updating the shared `seen` hash set. Returns stats.

    Documents are streamed straight to the output files, so memory stays flat even for multi-GB sources.
    """
    stats: Counter = Counter()
    jobs = ((lines, name in WEB_SOURCES) for lines in read_line_batches(RAW_DIR / f"{name}.jsonl.gz", BATCH_LINES))
    with (
        JsonlWriter(CLEAN_DIR / "train" / f"{name}.jsonl.gz") as train,
        JsonlWriter(CLEAN_DIR / "val" / f"{name}.jsonl.gz") as val,
    ):
        writers = {"train": train, "val": val}
        for kept, filtered, license in imap_bounded(pool, clean_batch, jobs):
            stats["raw_docs"] += len(kept) + filtered
            stats["filtered"] += filtered
            stats["license"] = license  # type: ignore[assignment]
            for digest, split, line, n_bytes in kept:
                if digest in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(digest)
                writers[split].write_line(line)
                stats[f"{split}_docs"] += 1
                stats[f"{split}_bytes"] += n_bytes
    return stats


def write_stats(all_stats: dict[str, Counter]) -> None:
    """Write a markdown table of per-source counts, sizes and licences."""
    total_bytes = sum(s["train_bytes"] for s in all_stats.values()) or 1
    rows = [
        "| source | raw docs | filtered | dups | train docs | train MB | share | val docs | license |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, s in all_stats.items():
        rows.append(
            f"| {name} | {s['raw_docs']:,} | {s['filtered']:,} | {s['duplicates']:,} | {s['train_docs']:,} | "
            f"{s['train_bytes'] / 1e6:.1f} | {s['train_bytes'] / total_bytes:.1%} | "
            f"{s['val_docs']:,} | {s['license']} |"
        )
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(
        "# Clean corpus statistics\n\nGenerated by `python -m nanolm.data.clean`.\n\n" + "\n".join(rows) + "\n"
    )
    print("\n".join(rows))


def main() -> None:
    """Clean every source that has been collected, in `SOURCES` (priority) order."""
    seen: set[bytes] = set()
    all_stats = {}
    with Pool() as pool:
        for name in SOURCES:
            if not (RAW_DIR / f"{name}.jsonl.gz").exists():
                print(f"[{name}] not collected, skipping")
                continue
            all_stats[name] = clean_source(name, seen, pool)
            print(f"[{name}] {dict(all_stats[name])}", flush=True)
    (CLEAN_DIR / "stats.json").write_text(json.dumps(all_stats, indent=2))
    write_stats(all_stats)


if __name__ == "__main__":
    main()
