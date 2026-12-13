# SPDX-License-Identifier: Apache-2.0
"""Radix top-k for Qwen4 sparse prefill index scores."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from vllm_metal import envs
from vllm_metal.attention.impls.qsa_prefill_scores import MAX_SCORE_ROWS, MIN_SCORE_ROWS
from vllm_metal.metal import _read_v2_metal_source

logger = logging.getLogger(__name__)
_THREADS = 256
_COLUMNS_PER_WORD = _THREADS * 32
_MAX_MASK_WORDS = 4
_topk_ready: dict[int, bool] = {}

_RADIX_HEADER = """
inline uint qsa_score_key(float score) {
    const uint bits = as_type<uint>(score);
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0xffffffffu;
    if (magnitude == 0) return 0x80000000u;
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}
"""


@cache
def _radix_topk_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_radix_top512",
        input_names=["scores", "visible"],
        output_names=["selected"],
        header=_RADIX_HEADER,
        source=_read_v2_metal_source("qwen4_qsa_radix_topk.metal"),
    )


def try_qsa_radix_topk(
    scores: mx.array, visible: mx.array, *, topk: int
) -> mx.array | None:
    """Select visible blocks in position order for up to 32,768 columns."""
    if (
        envs.VLLM_METAL_DISABLE_NAX
        or mx.default_device() != mx.gpu
        or topk != 512
        or scores.ndim != 3
        or scores.shape[0] != 1
        or not MIN_SCORE_ROWS <= scores.shape[1] <= MAX_SCORE_ROWS
        or not 1024 <= scores.shape[2] <= _MAX_MASK_WORDS * _COLUMNS_PER_WORD
        or scores.dtype != mx.float32
        or visible.shape != scores.shape[:2]
        or visible.dtype != mx.int32
    ):
        return None

    # Each thread compacts a contiguous slice, one 32-bit mask at a time.
    # A failed wider specialization must not disable shorter contexts.
    _, rows, columns = scores.shape
    words = (columns + _COLUMNS_PER_WORD - 1) // _COLUMNS_PER_WORD
    ready = _topk_ready.get(words)
    if ready is False:
        return None
    try:
        (selected,) = _radix_topk_kernel()(
            inputs=[scores[0], visible[0]],
            template=[("MASK_WORDS", words)],
            grid=(_THREADS, rows, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(1, rows, topk)],
            output_dtypes=[mx.int32],
        )
        if ready is None:
            mx.eval(selected)
            _topk_ready[words] = True
    except RuntimeError as exc:
        if ready:
            raise
        _topk_ready[words] = False
        logger.warning("Qwen4 radix top-k unavailable for %d words: %s", words, exc)
        return None
    return selected
