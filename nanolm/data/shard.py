"""Tokenize the clean corpus into flat `uint16` token shards for model training.

    uv run python -m nanolm.data.shard

Output: `data/tokens/{train,val}_NNN.bin` (raw little-endian uint16, read with `np.memmap`)
and `data/tokens/meta.json` (token counts per source and per shard).

Every document is prefixed with `<|bos|>`, so the model sees where documents start and the
training loader can cut random windows anywhere: a 32,768-token vocabulary fits in 16 bits,
which halves disk and memory compared with int32.

Worker processes parse and encode batches of raw lines; results return in order (see
`nanolm.parallel`), so the shards are identical to a serial run's.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from nanolm.data.clean import CLEAN_DIR
from nanolm.data.document import parse_line, read_line_batches
from nanolm.data.fetch import DATA_DIR
from nanolm.parallel import imap_bounded
from nanolm.tokenizers.bpe import BPETokenizer
from nanolm.tokenizers.train import TOKENIZER_DIR

TOKENS_DIR = DATA_DIR / "tokens"
SHARD_TOKENS = 100_000_000
BATCH_DOCS = 4096


class ShardWriter:
    """Accumulates token arrays and writes a shard each time `SHARD_TOKENS` tokens are buffered."""

    def __init__(self, split: str) -> None:
        """Start an empty buffer for `split` ("train" or "val")."""
        self.split, self.buffer, self.size, self.shards = split, [], 0, []

    def add(self, tokens: np.ndarray) -> None:
        """Buffer tokens, flushing full shards to disk."""
        self.buffer.append(tokens)
        self.size += len(tokens)
        if self.size >= SHARD_TOKENS:
            self.flush()

    def flush(self) -> None:
        """Write whatever is buffered as the next shard."""
        if not self.size:
            return
        path = TOKENS_DIR / f"{self.split}_{len(self.shards):03d}.bin"
        np.concatenate(self.buffer).tofile(path)
        self.shards.append({"path": path.name, "tokens": self.size})
        print(f"  wrote {path} ({self.size:,} tokens)")
        self.buffer, self.size = [], 0


def encode_batch(enc, bos: int, texts: list[str], num_threads: int = 1) -> np.ndarray:
    """Encode texts with tiktoken; prefix each with `bos`. One thread by default: callers are worker processes."""
    flat: list[int] = []
    for doc in enc.encode_ordinary_batch(texts, num_threads=num_threads):
        flat.append(bos)
        flat.extend(doc)
    return np.array(flat, dtype=np.uint16)


_enc, _bos = None, 0  # per-worker tokenizer, set by `_init_worker`


def _init_worker() -> None:
    """Load the tokenizer once per worker process instead of once per batch."""
    global _enc, _bos
    tok = BPETokenizer.load(TOKENIZER_DIR)
    _enc, _bos = tok.to_tiktoken(), tok.bos_id


def encode_lines(lines: list[str]) -> np.ndarray:
    """Worker: parse a batch of raw JSON lines and encode their texts into one bos-separated array."""
    return encode_batch(_enc, _bos, [parse_line(line).text for line in lines])


def main() -> None:
    """Tokenize every clean source of both splits into shards and write `meta.json`."""
    tok = BPETokenizer.load(TOKENIZER_DIR)
    assert tok.vocab_size <= 2**16, "uint16 shards need vocab_size <= 65536"
    TOKENS_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict = {
        "vocab_size": tok.vocab_size,
        "bos_id": tok.bos_id,
        "dtype": "uint16",
        "splits": {},
    }
    with Pool(initializer=_init_worker) as pool:
        for split in ["train", "val"]:
            writer, per_source = ShardWriter(split), {}
            for path in sorted((CLEAN_DIR / split).glob("*.jsonl.gz")):
                source, n = path.name.split(".")[0], 0
                for tokens in imap_bounded(pool, encode_lines, read_line_batches(path, BATCH_DOCS)):
                    writer.add(tokens)
                    n += len(tokens)
                per_source[source] = n
                print(f"[{split}] {source}: {n:,} tokens", flush=True)
            writer.flush()
            meta["splits"][split] = {
                "tokens_per_source": per_source,
                "shards": writer.shards,
            }
    Path(TOKENS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
