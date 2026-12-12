# SPDX-License-Identifier: Apache-2.0
"""Admission and first-use checks for Qwen4 decode and short MTP windows."""

from __future__ import annotations

import logging
from collections.abc import Callable

import mlx.core as mx

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext

logger = logging.getLogger(__name__)


def is_verify_window(ctx: PagedAttentionContext | None, x: mx.array) -> bool:
    """Only the complete BF16 text window of a single target request."""
    return (
        ctx is not None
        and ctx.verify_window_q in (2, 3)
        and ctx.num_decode_requests == len(ctx.offsets) == 1
        and ctx.num_decode_tokens == ctx.verify_window_q
        and ctx.cu_seqlens == [0, ctx.verify_window_q]
        and ctx.segment_positions is None
        and not ctx.all_rows_consumed
        and not ctx.qwen4_final_tail_rows
        and x.ndim == 3
        and x.shape[:2] == (1, ctx.verify_window_q)
        and x.dtype == mx.bfloat16
        and envs.VLLM_METAL_EXPERIMENT_QWEN4_MTP
        and mx.default_device() == mx.gpu
    )


class VerifyFusion:
    """Validate each width once. The two calls must not share mutable outputs."""

    def __init__(self, name: str):
        self.name = name
        self.ready: dict[int, bool] = {}

    def run[T: (mx.array, tuple[mx.array, ...])](
        self, rows: int, fused: Callable[[], T], reference: Callable[[], T]
    ) -> T:
        ready = self.ready.get(rows)
        if ready is not None:
            return fused() if ready else reference()

        expected = reference()
        phase = "decode" if rows == 1 else "verify"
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
