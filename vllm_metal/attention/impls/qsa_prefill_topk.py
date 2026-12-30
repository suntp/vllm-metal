# SPDX-License-Identifier: Apache-2.0
"""Radix top-k for Qwen4 sparse prefill index scores."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from vllm_metal import envs
from vllm_metal.attention.impls.qsa_prefill_scores import score_window_rows
from vllm_metal.metal import _read_v2_metal_source

logger = logging.getLogger(__name__)
_THREADS = 256
_COLUMNS_PER_WORD = _THREADS * 32
_topk_ready: dict[tuple[int, int, int], bool] = {}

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
def _radix_topk_kernel(tail: int = 0):
    return mx.fast.metal_kernel(
        name="qwen4_qsa_radix_top512" + (f"_tree_{tail}" if tail else ""),
        input_names=["scores", "visible"] + (["columns", "extra"] if tail else []),
        output_names=["selected"],
        header=_RADIX_HEADER + (f"#define TREE_KEY {tail}\n" if tail else ""),
        source=_read_v2_metal_source("qwen4_qsa_radix_topk.metal"),
    )


def try_qsa_radix_topk(
    scores: mx.array,
    visible: mx.array,
    *,
    topk: int,
    tail: tuple[mx.array, mx.array] | None = None,
) -> mx.array | None:
    """Compact visible blocks in position order, sizing masks to the score tile."""
    if (
        envs.VLLM_METAL_DISABLE_NAX
        or mx.default_device() != mx.gpu
        or topk != 512
        or scores.ndim != 3
        or scores.shape[0] != 1
        or scores.shape[2] < topk
        or not 0 < scores.shape[1] <= score_window_rows(scores.shape[2])
        or scores.dtype != mx.float32
        or visible.shape != scores.shape[:2]
        or visible.dtype != mx.int32
    ):
        return None

    # Each thread compacts a contiguous slice, one 32-bit mask at a time.
    # A failed wider specialization must not disable shorter contexts.
    _, rows, columns = scores.shape
    # Two words per lane fill the short specialization. For wider
    # rows spread the remaining words over twice as many readers.
    threads = 2 * _THREADS if columns > 2 * _COLUMNS_PER_WORD else _THREADS
    words = (columns + 32 * threads - 1) // (32 * threads)
    count = 0
    if tail is not None:
        group, score = tail
        count = 1 if score.ndim == 1 else score.shape[-1]
        if (
            group.shape != (rows,)
            or (score.shape != (rows,) and score.shape != (rows, count))
            or not count
            or group.dtype != mx.int32
            or score.dtype != mx.float32
        ):
            return None
    key = (threads, words, count)
    ready = _topk_ready.get(key)
    if ready is False:
        return None
    try:
        # Integer indexing uses take in MLX and gathers the full score matrix.
        # Both batch axes are singleton, so a view preserves the kernel layout.
        (selected,) = _radix_topk_kernel(count)(
            inputs=[
                mx.squeeze(scores, axis=0),
                mx.squeeze(visible, axis=0),
                *(tail or ()),
            ],
            template=[("MASK_WORDS", words), ("THREADS", threads)],
            grid=(threads, rows, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(1, rows, topk)],
            output_dtypes=[mx.int32],
        )
        if ready is None:
            mx.eval(selected)
            _topk_ready[key] = True
    except RuntimeError as exc:
        if ready:
            raise
        _topk_ready[key] = False
        logger.warning("Qwen4 radix top-k unavailable for %d words: %s", words, exc)
        return None
    return selected
