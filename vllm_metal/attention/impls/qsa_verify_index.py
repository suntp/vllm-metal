# SPDX-License-Identifier: Apache-2.0
"""QSA compression and rotary projections shared by packed verification."""

from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm

from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source


def text_positions(pos: mx.array) -> mx.array:
    return mx.broadcast_to(pos[None, None], (3, 1, pos.size))


def _rotate_index_query(indexer, query, positions):
    normalized = indexer.q_layernorm(query).transpose(1, 0, 2)[None]
    return indexer._apply_rope(normalized, positions)


_index_check = VerifyFusion("QSA index projection and tail")


@cache
def _index_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_verify_index",
        input_names=[
            "raw",
            "history",
            "windows",
            "ends",
            "groups",
            "qw",
            "kw",
            "eps",
            "freq",
        ],
        output_names=["iq", "key", "tails"],
        source=_read_v2_metal_source("qwen4_qsa_verify_index.metal"),
        compile_options={"math_mode": "safe"},
    )


def index_rows(index, raw, history, windows, ends, groups):
    """Pool the closing block and keep each row's uncommitted suffix separate."""

    def reference():
        iq = _rotate_index_query(index, raw[:, :-1], text_positions(ends - 1)).swapaxes(
            0, 2
        )
        sequence = mx.concatenate([history, raw[:, -1]], axis=0)[windows]
        pooled = sequence[:, :4].astype(mx.float32).mean(axis=1).astype(raw.dtype)
        key = index._apply_rope(
            index.k_layernorm(pooled)[None, None], text_positions(groups * 4)
        )[0, 0]
        tails = mx.where(
            (ends // 4 > groups)[:, None, None], sequence[:, 4:7], sequence[:, :3]
        )
        return iq, key, tails

    rows = raw.shape[0]
    if (
        raw.shape != (rows, 5, 128)
        or raw.dtype != mx.bfloat16
        or history.dtype != raw.dtype
        or history.ndim != 2
        or history.shape[-1] != 128
        or windows.shape != (rows, 7)
        or ends.shape != groups.shape
        or ends.shape != (rows,)
        or windows.dtype != mx.int32
        or groups.dtype != mx.int32
        or ends.dtype != mx.int32
        or any(
            type(norm) is not Qwen4ExpRMSNorm
            or norm.group_size is not None
            or norm.weight.shape != (128,)
            or norm.weight.dtype != raw.dtype
            for norm in (index.q_layernorm, index.k_layernorm)
        )
        or index.rotary_emb.dim != 64
        or index.rotary_emb.pairing != "half_split"
        or not index.rotary_emb.fused_apply
        or index.rotary_emb.attention_scaling != 1.0
        or index.rotary_emb.inv_freq.dtype != mx.float32
        or index.rotary_emb.inv_freq.shape != (32,)
        or index.q_layernorm.eps != index.k_layernorm.eps
    ):
        return reference()

    def fused():
        return tuple(
            _index_kernel()(
                inputs=[
                    raw,
                    history,
                    windows,
                    ends,
                    groups,
                    index.q_layernorm.weight,
                    index.k_layernorm.weight,
                    mx.array([index.q_layernorm.eps], mx.float32),
                    index.rotary_emb.inv_freq,
                ],
                template=[("History", history.shape[0])],
                grid=(32 * 5, rows, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, 4, 1, 128), (rows, 128), (rows, 3, 128)],
                output_dtypes=[raw.dtype] * 3,
            )
        )

    return _index_check.run(rows, fused, reference, phase="verify")
