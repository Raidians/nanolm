"""Process-parallel map shared by the data pipeline and tokenizer training.

The heavy steps (cleaning, chunk counting, encoding) work on each document independently, so they fan
out over every core in batches. Results come back in input order, which keeps parallel output
byte-identical to a serial run. The number of batches in flight is bounded, so memory stays flat on
multi-GB files: `Pool.imap` would read its whole input ahead into a queue if the workers or the
consumer are slower than the reader.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from multiprocessing.pool import Pool
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def imap_bounded(pool: Pool, fn: Callable[[T], R], items: Iterable[T], ahead: int | None = None) -> Iterator[R]:
    """Yield `fn(item)` for each item, in order, computed by `pool` with at most `ahead` items in flight.

    `ahead` defaults to twice the core count: enough to keep every worker busy while the caller
    consumes results, small enough that only a few batches are ever held in memory.
    """
    ahead = ahead or 2 * (os.cpu_count() or 1)
    pending: deque = deque()
    for item in items:
        pending.append(pool.apply_async(fn, (item,)))
        if len(pending) >= ahead:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()
