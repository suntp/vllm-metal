# SPDX-License-Identifier: Apache-2.0
"""Admission and first-use checks for Qwen4 decode and short MTP windows."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise

import mlx.core as mx
from vllm import envs as vllm_envs

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.metal import get_ops

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VerifyPolicy:
    """Forward-wide decisions. Layers still check their weights and activations."""

    rows: int
    mixed_hc: bool
    project_hc: bool
    fuse_hc: bool
    fuse_gdn: bool
    fuse_moe: bool
    fuse_qsa: bool
    metal_available: bool

    def matches(self, x: mx.array, width: int) -> bool:
        return x.shape == (1, self.rows, width) and x.dtype == mx.bfloat16


@dataclass(slots=True)
class VerifyGraph:
    """Immutable index arrays shared by layers of this forward only."""

    _slots: dict[tuple[int, ...], mx.array] = field(default_factory=dict)
    _positions: dict[tuple[int, int], mx.array] = field(default_factory=dict)

    def slot_ids(self, ids: list[int]) -> mx.array:
        key = tuple(ids)
        indices = self._slots.get(key)
        if indices is None:
            indices = self._slots[key] = mx.array(ids, dtype=mx.int32)
        return indices

    def position_span(self, positions: mx.array, start: int, stop: int) -> mx.array:
        # All QSA layers see the same text positions, including at 8K where
        # only some adjacent depths can share their compression groups.
        key = start, stop
        span = self._positions.get(key)
        if span is None:
            span = self._positions[key] = positions[..., start:stop]
        return span


def _single_text_window(ctx: PagedAttentionContext) -> bool:
    return (
        ctx.verify_window_q in (2, 3)
        and ctx.num_decode_requests == len(ctx.offsets) == 1
        and ctx.num_decode_tokens == ctx.verify_window_q
        and ctx.cu_seqlens == [0, ctx.verify_window_q]
        and ctx.segment_positions is None
        and not ctx.all_rows_consumed
        and not ctx.qwen4_final_tail_rows
        and ctx.qwen4_mtp_max_seqs > 0
        and mx.default_device() == mx.gpu
    )


# Minimum packed work for the MLX affine matrix path. A Q8 stream
# reduction covers a half tile before requiring a second accumulator.
MIN_MATRIX_ROWS = 6
Q8_TILE_ROWS = 8


def _matrix_rows(ctx: PagedAttentionContext) -> int:
    """MLX may use a different reduction for an entire verification matrix."""
    rows = ctx.num_decode_tokens
    n = ctx.num_decode_requests
    cu = ctx.cu_seqlens
    if not (
        0 < n <= ctx.qwen4_mtp_max_seqs
        and n == len(ctx.offsets)
        and cu is not None
        and len(cu) == n + 1
        and cu[0] == 0
        and cu[-1] == rows
        and ctx.segment_positions is None
        and ctx.segment_bidi_ranges is None
        and not ctx.all_rows_consumed
        and not ctx.qwen4_final_tail_rows
    ):
        return 0
    # Long copies can coexist with ordinary MTP. Only independent projections
    # use all rows. The attention kernels still need the request boundaries.
    widths = [end - start for start, end in pairwise(cu)]
    if min(widths) < 1 or max(widths) != ctx.verify_window_q:
        return 0
    if n > 1 and rows < MIN_MATRIX_ROWS:
        return 0
    if ctx.verify_window_q <= 3 and not ctx.is_qwen4_verify_batch:
        return 0
    if (
        vllm_envs.VLLM_BATCH_INVARIANT
        or envs.VLLM_METAL_DISABLE_NAX
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or not get_ops().nax_supported()
    ):
        return 0
    return rows


def prepare_verify_window(ctx: PagedAttentionContext | None) -> None:
    """Snapshot after the runner has finished setting positions and row layout."""
    if ctx is None:
        return
    ctx.qwen4_matrix_rows = _matrix_rows(ctx)
    ctx.qwen4_verify_graph = None
    ctx.qwen4_verify_policy = None
    ctx.qwen4_verify_index_ple = False
    if not _single_text_window(ctx):
        return
    if envs.VLLM_METAL_QWEN4_MTP_SLIM_GRAPH:
        ctx.qwen4_verify_graph = VerifyGraph()
    ctx.qwen4_verify_index_ple = envs.VLLM_METAL_QWEN4_MTP_INDEX_PLE
    if envs.VLLM_METAL_QWEN4_MTP_CACHE_VERIFY:
        metal = mx.metal.is_available()
        ctx.qwen4_verify_policy = VerifyPolicy(
            rows=ctx.verify_window_q,
            mixed_hc=envs.VLLM_METAL_QWEN4_MIXED_HC and not envs.VLLM_METAL_DISABLE_NAX,
            project_hc=envs.VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION and metal,
            fuse_hc=envs.VLLM_METAL_QWEN4_VERIFY_HC_FUSED,
            fuse_gdn=envs.VLLM_METAL_QWEN4_VERIFY_GDN_FUSED,
            fuse_moe=envs.VLLM_METAL_QWEN4_VERIFY_MOE_FUSED,
            fuse_qsa=envs.VLLM_METAL_QWEN4_VERIFY_QSA_FUSED,
            metal_available=metal,
        )


def is_verify_window(ctx: PagedAttentionContext | None, x: mx.array) -> bool:
    """Only the complete BF16 text window of a single target request."""
    return (
        ctx is not None
        and ctx.verify_window_q in (2, 3)
        and x.ndim == 3
        and x.shape[:2] == (1, ctx.verify_window_q)
        and x.dtype == mx.bfloat16
        and (ctx.qwen4_verify_policy is not None or _single_text_window(ctx))
    )


def is_matrix_verify(ctx: PagedAttentionContext, x: mx.array, min_rows: int) -> bool:
    """Only complete wide BF16 windows use the same matrix as prefill."""
    return (
        x.shape[1] == ctx.qwen4_matrix_rows >= min_rows
        and ctx.verify_window_q > 3
        and x.dtype == mx.bfloat16
    )


class VerifyFusion:
    """Validate each width once. The two calls must not share mutable outputs."""

    def __init__(self, name: str):
        self.name = name
        self.ready: dict[int, bool] = {}

    def run[T: (mx.array, tuple[mx.array, ...])](
        self,
        rows: int,
        fused: Callable[[], T],
        reference: Callable[[], T],
        *,
        phase: str | None = None,
    ) -> T:
        ready = self.ready.get(rows)
        if ready is not None:
            return fused() if ready else reference()

        expected = reference()
        phase = phase or ("verify" if rows in (2, 3) else "decode")
        refs = expected if isinstance(expected, tuple) else (expected,)
        # Keep the reference (including GDN rollback state) independent of
        # a failed lazy dispatch, and surface errors in the reference itself.
        mx.eval(*refs)
        try:
            actual = fused()
            outputs = actual if isinstance(actual, tuple) else (actual,)
            matches = [
                mx.array_equal(a.view(mx.uint16), b.view(mx.uint16))
                for a, b in zip(outputs, refs, strict=True)
            ]
            if mx.all(mx.stack(matches)).item():
                self.ready[rows] = True
                logger.info("Qwen4 %s %s active for q=%d", phase, self.name, rows)
                return actual
            reason = "bitwise mismatch"
        except (RuntimeError, ValueError) as exc:
            # MLX reports a device-specific threadgroup limit as invalid_argument.
            if isinstance(
                exc, ValueError
            ) and "maximum allowed threads per threadgroup" not in str(exc):
                raise
            reason = str(exc)
        self.ready[rows] = False
        logger.warning(
            "Qwen4 %s %s disabled for q=%d: %s", phase, self.name, rows, reason
        )
        return expected
