# SPDX-License-Identifier: Apache-2.0
"""Host-side choice between the two NAX prefill pipelines.

``pagedattention_nax.metal`` compiles a split pipeline, which skips bounds
checks on complete KV tiles of full 64-row Q blocks, and an unsplit one that
keeps the original single guarded loop.  Outputs are identical; only speed
differs.  The split pipeline speeds up full Q blocks but slows the guarded
tiles of partial blocks (a sequence's last block when its length is not a
multiple of 64, and decode rows), and a launch with only a few full blocks
does not fill the GPU enough to hide that.

The choice needs every sequence's query and KV length, which the kernel
dispatcher can only read from the GPU.  The attention context holds them on
the CPU, so the rule is evaluated here once per forward and passed down as
``nax_split_hint``. The D64-D256 thresholds were calibrated on an M5 Max
(BF16, block size 16). D512 uses two output slices to reduce the split kernel's live
accumulator state; short and partial-dominated launches keep the original loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

_BQ = 64  # Q rows per ordinary NAX threadgroup
_GROUPED_BQ = 16
_TILE_KV = 32  # KV tokens per tile
# Fewer full Q blocks than this leave too little split work to pay for the
# slower partial blocks (measured: one to three full blocks lose 1-12%).
MIN_FULL_BLOCKS = 4


@dataclass(frozen=True)
class NaxTileWork:
    """Q-block and KV-tile counts for one view of a forward's batch."""

    full_blocks: int = 0
    full_tiles: int = 0
    partial_tiles: int = 0
    max_kv_tokens: int = 0
    query_blocks: int = 0
    grouped_query_blocks: int = 0


def _tiles(kv_end: int) -> int:
    return (kv_end + _TILE_KV - 1) // _TILE_KV


def _first_window_tile(q_abs: int, sliding_window: int) -> int:
    return max(0, (q_abs + 1 - sliding_window) // _TILE_KV)


def nax_tile_work(
    cu_seqlens: Sequence[int], kv_lens: Sequence[int], sliding_window: int = -1
) -> NaxTileWork:
    """Count tiles for one view using its CPU query and KV lengths."""
    return nax_tile_work_views(cu_seqlens, kv_lens, sliding_window)[0]


def nax_tile_work_views(
    cu_seqlens: Sequence[int],
    kv_lens: Sequence[int],
    sliding_window: int = -1,
    *,
    prefill_start: int | None = None,
) -> tuple[NaxTileWork, NaxTileWork | None]:
    """Count the whole batch and an optional proper prefill suffix in one pass.

    Each sequence contributes independently. Restart the counters at the
    decode/prefill boundary so the prefill rows are only visited once.
    With no boundary, only the whole-batch count is needed.
    """
    if len(cu_seqlens) != len(kv_lens) + 1:
        raise ValueError("cu_seqlens must have one more entry than kv_lens")

    if prefill_start is not None and not 0 < prefill_start < len(kv_lens):
        raise ValueError("prefill_start must identify a nonempty suffix")

    windowed = sliding_window >= 0
    prefix = None
    max_kv_tokens = 0
    full_blocks = full_tiles = partial_tiles = 0
    query_blocks = grouped_query_blocks = 0
    for i, kv in enumerate(kv_lens):
        if i == prefill_start:
            prefix = NaxTileWork(
                full_blocks,
                full_tiles,
                partial_tiles,
                max_kv_tokens,
                query_blocks,
                grouped_query_blocks,
            )
            full_blocks = full_tiles = partial_tiles = 0
            max_kv_tokens = 0
            query_blocks = grouped_query_blocks = 0
        q = cu_seqlens[i + 1] - cu_seqlens[i]
        if q <= 0:
            continue
        context = kv - q
        max_kv_tokens = max(max_kv_tokens, kv)
        n_full, tail = divmod(q, _BQ)
        full_blocks += n_full
        query_blocks += n_full + bool(tail)
        grouped_query_blocks += (q + _GROUPED_BQ - 1) // _GROUPED_BQ
        if windowed:
            for j in range(n_full):
                start = context + j * _BQ
                full_tiles += _tiles(start + _BQ) - _first_window_tile(
                    start, sliding_window
                )
        elif n_full:
            # Full Q blocks add 2, 4, ..., 2*n_full KV32 tiles to the prefix.
            full_tiles += n_full * (_tiles(context) + n_full + 1)
        if tail:
            partial_tiles += _tiles(kv)
            if windowed:
                partial_tiles -= _first_window_tile(
                    context + n_full * _BQ, sliding_window
                )
    work = NaxTileWork(
        full_blocks,
        full_tiles,
        partial_tiles,
        max_kv_tokens,
        query_blocks,
        grouped_query_blocks,
    )
    if prefix is None:
        return work, None
    whole = NaxTileWork(
        prefix.full_blocks + full_blocks,
        prefix.full_tiles + full_tiles,
        prefix.partial_tiles + partial_tiles,
        max(prefix.max_kv_tokens, max_kv_tokens),
        prefix.query_blocks + query_blocks,
        prefix.grouped_query_blocks + grouped_query_blocks,
    )
    return whole, work


def nax_split_hint(work: NaxTileWork, head_size: int) -> int:
    """1 to use the split pipeline, 0 for the original loop."""
    if head_size > 512 or work.full_blocks < MIN_FULL_BLOCKS:
        return 0
    # D256 sees a larger speedup per full tile than the other head sizes.
    factor = 1 if head_size == 256 else 8
    return int(work.full_tiles >= factor * work.partial_tiles)


def nax_split_kwargs(
    work: NaxTileWork | None,
    head_size: int,
    *,
    prefill_work: NaxTileWork | None = None,
) -> dict[str, int | tuple[int, int]]:
    """Build NAX hints for the batch and its optional prefill suffix.

    Missing lengths keep the guarded loop. Native uses the suffix hint only
    when it separates the leading decode rows.
    """
    kwargs: dict[str, int | tuple[int, int]] = {
        "nax_split_hint": 0 if work is None else nax_split_hint(work, head_size)
    }
    if prefill_work is not None:
        kwargs["nax_prefill_split_hint"] = nax_split_hint(prefill_work, head_size)
    suffix = prefill_work if prefill_work is not None else work
    if suffix is not None and head_size == 256:
        kwargs["nax_max_prefill_kv"] = suffix.max_kv_tokens
        kwargs["nax_prefill_q_blocks"] = (
            suffix.query_blocks,
            suffix.grouped_query_blocks,
        )
    return kwargs
