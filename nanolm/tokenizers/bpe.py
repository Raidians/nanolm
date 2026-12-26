"""Byte-level BPE tokenizer, trained from scratch and served through tiktoken.

How text becomes numbers:

1. **Pre-tokenisation.** A regex (`SPLIT_PATTERN`, the GPT-4o / o200k pattern) cuts text into
   chunks: words with their leading space, numbers of up to 3 digits, punctuation runs, whitespace.
   Merges never cross a chunk boundary, so "dog." and "dog!" share the token " dog".
2. **Bytes.** Each chunk is UTF-8 encoded. The 256 byte values are the base vocabulary, so any
   input can be encoded: there is no "unknown token".
3. **Merges.** Training repeatedly finds the most frequent adjacent pair of tokens and fuses it
   into a new token, until the vocabulary is full. The order of merges is the tokenizer.
4. **Encoding** a chunk repeatedly merges the adjacent pair whose fused bytes have the lowest rank
   (earliest learned). This is exactly tiktoken's algorithm, so `to_tiktoken()` gives a fast
   Rust encoder that produces identical ids.

References: Sennrich et al. 2016 (BPE for NMT), Radford et al. 2019 (GPT-2 byte-level BPE),
karpathy/minbpe, and the toy version at
https://github.com/Mathews-Tom/no-magic/blob/main/01-foundations/microtokenizer.py
"""

from __future__ import annotations

import base64
import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import regex
import tiktoken

# GPT-4o (o200k_base) split pattern. Compared to GPT-2/GPT-4 it also splits on case changes
# ("GetProcAddress" -> "Get", "Proc", "Address"), handles contractions for any word, and keeps
# "/" attached to punctuation runs (paths, URLs). Digits are grouped 1-3 at a time.
SPLIT_PATTERN = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)
_SPLIT_RE = regex.compile(SPLIT_PATTERN)

# Special tokens live at the top of the id space. They are reserved now (including chat tokens for
# a later fine-tuning phase) so the tokenizer never has to be retrained to add them.
NAMED_SPECIAL_TOKENS = [
    "<|bos|>",  # start of a document; also the document separator in training shards
    "<|eos|>",  # end of a generated sequence
    "<|pad|>",  # padding for batched inference
    "<|system|>",  # chat: system prompt
    "<|user|>",  # chat: user turn
    "<|assistant|>",  # chat: assistant turn
    "<|end|>",  # chat: end of a turn
]
NUM_SPECIAL_TOKENS = 16
SPECIAL_TOKENS = NAMED_SPECIAL_TOKENS + [
    f"<|reserved_{i}|>" for i in range(NUM_SPECIAL_TOKENS - len(NAMED_SPECIAL_TOKENS))
]


def split_text(text: str) -> list[str]:
    """Split text into pre-tokenisation chunks with `SPLIT_PATTERN`."""
    return _SPLIT_RE.findall(text)


def count_chunks(texts: Iterable[str]) -> Counter[bytes]:
    """Count how often each pre-tokenisation chunk (as UTF-8 bytes) occurs in `texts`.

    Training works on these counts instead of the raw text: a corpus with a billion words has
    only a few million distinct chunks, so every merge step touches far less data.
    """
    counts: Counter[bytes] = Counter()
    for text in texts:
        counts.update(chunk.encode("utf-8") for chunk in _SPLIT_RE.findall(text))
    return counts


class BPETokenizer:
    """Byte-level BPE tokenizer.

    Attributes:
        ranks: token bytes -> id for the 256 bytes and every learned merge. The id doubles as the
            merge priority (lower = learned earlier), as in tiktoken's `mergeable_ranks`.
        special_tokens: special token string -> id (ids at the top of the vocabulary).
        vocab: id -> bytes, the inverse of `ranks` plus special tokens (used for decoding).
    """

    def __init__(self, ranks: dict[bytes, int], special_tokens: dict[str, int]) -> None:
        """Build a tokenizer from merge ranks and special tokens (see `train` and `load`)."""
        self.ranks = ranks
        self.special_tokens = special_tokens
        self.vocab = {i: b for b, i in ranks.items()}
        self.vocab.update({i: s.encode("utf-8") for s, i in special_tokens.items()})
        self._cache: dict[bytes, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        """Total number of token ids, special tokens included."""
        return len(self.vocab)

    @property
    def bos_id(self) -> int:
        """Id of `<|bos|>`, the document separator."""
        return self.special_tokens["<|bos|>"]

    # ------------------------------------------------------------------ training

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, verbose: bool = False) -> BPETokenizer:
        """Train a tokenizer on an iterable of documents. See `train_from_counts`."""
        return cls.train_from_counts(count_chunks(texts), vocab_size, verbose)

    @classmethod
    def train_from_counts(cls, chunk_counts: Counter[bytes], vocab_size: int, verbose: bool = False) -> BPETokenizer:
        """Learn merges from chunk counts until the vocabulary has `vocab_size` ids.

        Each distinct chunk is a "word": a list of token ids plus how often it occurs.
        Pair statistics are kept incrementally instead of recounted after every merge:

        - `pair_counts[p]`: weighted count of pair `p` over all words.
        - `where[p]`: indices of words that contain (or once contained) `p`.
        - `heap`: max-heap of `(-count, pair)`. Entries go stale when counts change; a popped
          entry is used only if its count still matches `pair_counts` (lazy deletion).

        A merge only rewrites the words in `where[best]`, so its cost is proportional to how
        often the pair occurs, not to the corpus size. Ties break toward the smaller pair ids,
        which makes training deterministic.

        If a merge produces bytes that already have a token (e.g. "a"+"bc" after "ab"+"c"),
        the existing id is reused. Every byte string has one id, as tiktoken requires.
        """
        num_merges = vocab_size - 256 - NUM_SPECIAL_TOKENS
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + NUM_SPECIAL_TOKENS}")

        words = [list(chunk) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())
        pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (word, freq) in enumerate(zip(words, freqs)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq
                where[pair].add(wi)
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        ranks = {bytes([i]): i for i in range(256)}
        vocab = {i: bytes([i]) for i in range(256)}
        while len(ranks) < 256 + num_merges and heap:
            neg_count, best = heapq.heappop(heap)
            if pair_counts.get(best, 0) != -neg_count or neg_count == 0:
                continue  # stale heap entry
            merged = vocab[best[0]] + vocab[best[1]]
            new_id = ranks.setdefault(merged, len(ranks))
            vocab[new_id] = merged

            changed: set[tuple[int, int]] = set()
            for wi in where.pop(best):
                word, freq = words[wi], freqs[wi]
                new_word = _merge(word, best, new_id)
                if len(new_word) == len(word):
                    continue  # stale index: pair no longer in this word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freq
                    changed.add(pair)
                for pair in zip(new_word, new_word[1:]):
                    pair_counts[pair] += freq
                    where[pair].add(wi)
                    changed.add(pair)
                words[wi] = new_word
            pair_counts.pop(best, None)
            changed.discard(best)
            for pair in changed:
                if pair_counts[pair] > 0:
                    heapq.heappush(heap, (-pair_counts[pair], pair))
                else:
                    del pair_counts[pair]

            if verbose and (len(ranks) - 256) % 1000 == 0:
                print(f"  merge {len(ranks) - 256:>6}/{num_merges}: {merged!r} (count {-neg_count})")

        special_tokens = {s: len(ranks) + i for i, s in enumerate(SPECIAL_TOKENS)}
        return cls(ranks, special_tokens)

    # ------------------------------------------------------------------ encoding

    def encode(self, text: str) -> list[int]:
        """Encode text to ids (pure Python reference). Special-token strings are treated as text.

        Use `to_tiktoken().encode_ordinary` for speed; both give identical ids.
        """
        ids: list[int] = []
        for chunk in split_text(text):
            data = chunk.encode("utf-8")
            if data not in self._cache:
                self._cache[data] = self._encode_chunk(data)
            ids.extend(self._cache[data])
        return ids

    def _encode_chunk(self, data: bytes) -> list[int]:
        """Encode one chunk: repeatedly fuse the adjacent pair with the lowest rank (leftmost on ties)."""
        parts = [data[i : i + 1] for i in range(len(data))]
        while len(parts) > 1:
            best_rank, best_i = None, -1
            for i in range(len(parts) - 1):
                rank = self.ranks.get(parts[i] + parts[i + 1])
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_i = rank, i
            if best_rank is None:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [self.ranks[p] for p in parts]

    def decode(self, ids: Iterable[int]) -> str:
        """Decode ids to text. Invalid UTF-8 (e.g. a sequence cut mid-character) becomes U+FFFD."""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def to_tiktoken(self, name: str = "nanolm") -> tiktoken.Encoding:
        """Return a tiktoken `Encoding` with the same merges, for fast (Rust, multithreaded) encoding."""
        return tiktoken.Encoding(
            name=name,
            pat_str=SPLIT_PATTERN,
            mergeable_ranks=self.ranks,
            special_tokens=self.special_tokens,
        )

    # ------------------------------------------------------------------ persistence

    def save(self, directory: str | Path) -> None:
        """Save to `directory`: `ranks.tiktoken` (base64 token, rank per line) + `config.json`."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        lines = (f"{base64.b64encode(b).decode()} {i}" for b, i in sorted(self.ranks.items(), key=lambda kv: kv[1]))
        (directory / "ranks.tiktoken").write_text("\n".join(lines) + "\n")
        config = {"pattern": SPLIT_PATTERN, "special_tokens": self.special_tokens}
        (directory / "config.json").write_text(json.dumps(config, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> BPETokenizer:
        """Load a tokenizer written by `save`."""
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config["pattern"] != SPLIT_PATTERN:
            raise ValueError("tokenizer was trained with a different split pattern")
        ranks = {}
        for line in (directory / "ranks.tiktoken").read_text().splitlines():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
        return cls(ranks, config["special_tokens"])


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`, left to right."""
    out = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
