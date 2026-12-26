"""Train the BPE tokenizer on a sample of the clean training corpus.

    uv run python -m nanolm.tokenizers.train [--sample-mb 200] [--vocab-size 32768]

The sample is balanced per source rather than following the corpus mix: Primus-FineWeb is 93% of
the corpus, and a proportional sample made CVE and Sigma compress worse (see docs/build-log.md).
Small curated sources go in whole, CVE, FineWeb-Edu and crypto-notes get fixed shares (`SAMPLE_SHARES`), and
Primus fills the rest. Within a source, each document is kept with probability
`target_bytes / source_bytes`, decided by its content hash (deterministic). Source sizes come from
`data/clean/stats.json`, so the corpus is read only once. The parent only decompresses lines; worker
processes parse, sample and count chunks (the slow pure-Python part).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

from nanolm.data.clean import CLEAN_DIR
from nanolm.data.document import parse_line, read_line_batches
from nanolm.parallel import imap_bounded
from nanolm.tokenizers.bpe import BPETokenizer, count_chunks

TOKENIZER_DIR = Path("artifacts/tokenizer")
BATCH_DOCS = 2000
SAMPLE_SHARES = {
    "cve": 0.15,
    "fineweb_edu": 0.25,
    "crypto_notes": 0.05,
}  # fixed shares of the sample
REST_SOURCE = "primus"  # fills the rest of the sample; every other source is included in full


def sample_rates(sample_bytes: int, source_bytes: dict[str, int]) -> dict[str, float]:
    """Return the fraction of each source to keep so the sample follows `SAMPLE_SHARES`."""
    targets = {
        name: SAMPLE_SHARES[name] * sample_bytes if name in SAMPLE_SHARES else size
        for name, size in source_bytes.items()
    }
    if REST_SOURCE in targets:
        targets[REST_SOURCE] = max(
            0,
            sample_bytes - sum(t for name, t in targets.items() if name != REST_SOURCE),
        )
    return {name: min(1.0, targets[name] / size) if size else 0.0 for name, size in source_bytes.items()}


def sample_jobs(sample_bytes: int) -> Iterator[tuple[list[str], float]]:
    """Yield (batch of raw JSON lines, keep rate per million) jobs covering every training file."""
    stats = json.loads((CLEAN_DIR / "stats.json").read_text())
    rates = sample_rates(sample_bytes, {name: s["train_bytes"] for name, s in stats.items()})
    for name, rate in rates.items():
        if rate > 0:
            for lines in read_line_batches(CLEAN_DIR / "train" / f"{name}.jsonl.gz", BATCH_DOCS):
                yield lines, rate * 1_000_000


def count_sampled(job: tuple[list[str], float]) -> Counter[bytes]:
    """Worker: parse a batch, keep the documents whose content hash falls in the sample, count their chunks."""
    lines, keep_per_million = job
    texts = []
    for line in lines:
        doc = parse_line(line)
        if int(doc.id[8:16], 16) % 1_000_000 < keep_per_million:
            texts.append(doc.text)
    return count_chunks(texts)


def main() -> None:
    """Sample the corpus, count chunks in parallel, learn merges, save to `artifacts/tokenizer/`."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-mb", type=float, default=200)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--out", type=Path, default=TOKENIZER_DIR)
    args = parser.parse_args()

    start = time.time()
    counts: Counter[bytes] = Counter()
    with Pool() as pool:
        for batch_counts in imap_bounded(pool, count_sampled, sample_jobs(int(args.sample_mb * 1e6))):
            counts.update(batch_counts)
    sampled_bytes = sum(len(chunk) * n for chunk, n in counts.items())
    count_time = time.time() - start
    print(f"counted {len(counts):,} distinct chunks in {sampled_bytes / 1e6:.0f} MB of text ({count_time:.0f}s)")

    start = time.time()
    tok = BPETokenizer.train_from_counts(counts, args.vocab_size, verbose=True)
    merge_time = time.time() - start
    print(f"learned {len(tok.ranks) - 256:,} merges in {merge_time:.0f}s; vocab size {tok.vocab_size:,}")

    tok.save(args.out)
    stats = {
        "sample_bytes": sampled_bytes,
        "distinct_chunks": len(counts),
        "vocab_size": tok.vocab_size,
        "count_seconds": round(count_time, 1),
        "merge_seconds": round(merge_time, 1),
    }
    (args.out / "train_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
