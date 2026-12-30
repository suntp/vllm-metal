# SPDX-License-Identifier: Apache-2.0
"""Host-side address checks for a batch of QSA page tables."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class QSAPageBatch:
    pages: np.ndarray
    write_slots: tuple[int, ...]


def prefix_pages(
    tables: list[list[int]],
    lengths: list[int],
    shape: tuple[int, ...],
    *,
    writing: list[int] | None = None,
) -> QSAPageBatch | None:
    """Validate all visible pages before issuing any in-place scatter.

    Read-only prefixes may be shared. A page receiving a new last row
    must belong to only one request, including for the raw key ring.
    """
    if len(shape) < 2:
        return None
    blocks, size = shape[:2]
    if (
        not lengths
        or len(tables) != len(lengths)
        or min(lengths) < 0
        or min(blocks, size) <= 0
        or blocks * size > 2**31
    ):
        return None
    counts = [(length + size - 1) // size for length in lengths]
    width = max(counts)
    used = [t[:n] for t, n in zip(tables, counts, strict=True)]
    if any(len(t) != n for t, n in zip(used, counts, strict=True)):
        return None
    first = min((min(t) for t in used if t), default=0)
    if first < 0 or any(t and max(t) >= blocks for t in used):
        return None
    slots: tuple[int, ...] = ()
    if writing:
        if any(i < 0 or i >= len(used) or not used[i] for i in writing):
            return None
        last = [used[i][-1] for i in writing]
        destinations = set(last)
        if len(destinations) != len(last) or sum(
            p in destinations for table in used for p in table
        ) != len(last):
            return None
        slots = tuple(
            page * size + (lengths[i] - 1) % size
            for i, page in zip(writing, last, strict=True)
        )
    pages = np.asarray(
        [list(t) + [first] * (width - len(t)) for t in used], dtype=np.int32
    )
    return QSAPageBatch(pages, slots)
