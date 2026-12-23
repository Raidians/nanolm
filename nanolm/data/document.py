"""The standard training record and its JSONL storage.

Every source, however it is published (STIX JSON, XML, markdown, YAML, web text), is converted to
`Document`s and stored as gzipped JSON Lines: one JSON object per line. JSONL streams (no need to
load a whole file), appends cheaply, and is readable with `zcat | head`.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Document:
    """One training document.

    Attributes:
        source: collector name, e.g. "attack", "cve", "fineweb_edu".
        text: the document text that the model trains on.
        url: where the text came from (for attribution and debugging).
        license: licence of the source, kept per document so mixes stay auditable.
        meta: free-form extras (ids, titles, dates) that are not trained on.
        id: sha1 of `text`; set automatically, used for dedup and the train/val split.
    """

    source: str
    text: str
    url: str = ""
    license: str = ""
    meta: dict = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        """Derive `id` from the text when it is not given."""
        if not self.id:
            self.id = text_id(self.text)


def text_id(text: str) -> str:
    """Stable content id: hex sha1 of the UTF-8 text."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class JsonlWriter:
    """Append documents one at a time to a gzipped JSONL file; use as a context manager.

    Writes go to a `.tmp` file that replaces `path` only when the block exits cleanly, so a crash never
    leaves a truncated file that later steps would mistake for a finished one. Streaming (rather than
    collecting a list first) keeps memory flat for multi-GB sources.
    """

    def __init__(self, path: str | Path) -> None:
        """Open the temp file next to `path`, creating parent directories."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.name + ".tmp")
        # Level 1, not the default 9: 4.7x faster to write (gzip was the slowest step of cleaning) for
        # files ~18% larger; level 6 is barely faster than 9.
        self.file = gzip.open(self.tmp, "wt", encoding="utf-8", compresslevel=1)
        self.count = 0

    def write(self, doc: Document) -> None:
        """Append one document as a JSON line."""
        self.write_line(to_line(doc))

    def write_line(self, line: str) -> None:
        """Append an already serialised line (from `to_line`), e.g. one prepared by a worker process."""
        self.file.write(line)
        self.count += 1

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Close; publish the file on success, delete the temp file on error."""
        self.file.close()
        if exc_type is None:
            self.tmp.replace(self.path)
        else:
            self.tmp.unlink(missing_ok=True)


def write_jsonl(docs: Iterable[Document], path: str | Path) -> int:
    """Write documents to a gzipped JSONL file (atomically, via a temp file). Returns the count."""
    with JsonlWriter(path) as writer:
        for doc in docs:
            writer.write(doc)
    return writer.count


def to_line(doc: Document) -> str:
    """Serialise a document as one JSON line (newline included)."""
    return json.dumps(asdict(doc), ensure_ascii=False) + "\n"


def parse_line(line: str) -> Document:
    """Parse one JSON line back into a document."""
    return Document(**json.loads(line))


def read_jsonl(path: str | Path) -> Iterator[Document]:
    """Stream documents from a gzipped JSONL file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield parse_line(line)


def read_line_batches(path: str | Path, size: int) -> Iterator[list[str]]:
    """Stream raw, unparsed JSON lines in lists of `size`.

    Decompressing is cheap (~0.3 s per 200 MB) but parsing is not, so the parent process reads lines
    and worker processes parse them (see `nanolm.parallel`).
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        while batch := list(itertools.islice(f, size)):
            yield batch
