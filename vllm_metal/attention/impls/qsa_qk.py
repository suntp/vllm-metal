# SPDX-License-Identifier: Apache-2.0
"""Prepare projected Qwen4 text queries and keys with MLX's FP32 row reduction."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpRMSNorm

from vllm_metal import envs
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_ready: bool | None = None


@cache
def _qk_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_prefill_qk",
        input_names=[
            "q_proj",
            "k_proj",
            "q_weight",
            "k_weight",
            "eps",
            "position_ids",
            "inv_freq",
        ],
        output_names=["queries", "keys"],
        source=_read_v2_metal_source("qwen4_qsa_qk_prefill.metal"),
    )


@cache
def _epsilon(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def _normalize_and_rotate(
    query: mx.array,
    key: mx.array,
    q_weight: mx.array,
    k_weight: mx.array,
    eps: float,
    positions: mx.array,
    inv_freq: mx.array,
) -> tuple[mx.array, mx.array]:
    rows = query.shape[1]
    q, k = _qk_kernel()(
        inputs=[query, key, q_weight, k_weight, _epsilon(eps), positions, inv_freq],
        template=[("T", query.dtype)],
        grid=(32 * 18, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, rows, 256), (1, 2, rows, 256)],
        output_dtypes=[query.dtype, key.dtype],
    )
    return q, k


def try_prefill_qk(
    inner: Qwen4ExpAttention, query: mx.array, key: mx.array, positions: mx.array
) -> tuple[mx.array, mx.array] | None:
    """Normalize and rotate one ordinary text segment using its absolute positions."""
    global _ready  # noqa: PLW0603
    rows = query.shape[1]
    if (
        not 2048 <= rows <= 8192
        or _ready is False
        or not envs.VLLM_METAL_QWEN4_QK_FUSION
        or envs.VLLM_METAL_DISABLE_NAX
        or type(inner) is not Qwen4ExpAttention
        or inner.training
        or query.shape != (1, rows, 8192)
        or key.shape != (1, rows, 512)
        or query.dtype != mx.bfloat16
        or key.dtype != query.dtype
        or positions.shape != (3, 1, rows)
        or positions.dtype != mx.int32
        or (inner.head_dim, inner.num_attention_heads, inner.num_key_value_heads)
        != (256, 16, 2)
        or mx.default_device() != mx.gpu
    ):
        return None
    q_norm, k_norm = inner.q_norm, inner.k_norm
    rotary = inner.rotary_emb
    if (
        type(q_norm) is not Qwen4ExpRMSNorm
        or type(k_norm) is not Qwen4ExpRMSNorm
        or q_norm.group_size is not None
        or k_norm.group_size is not None
        or q_norm.eps != k_norm.eps
        or q_norm.weight.shape != (256,)
        or k_norm.weight.shape != (256,)
        or q_norm.weight.dtype != query.dtype
        or k_norm.weight.dtype != query.dtype
        or rotary.dim != 64
        or rotary.pairing != "half_split"
        or not rotary.fused_apply
        or rotary.attention_scaling != 1.0
        or rotary.inv_freq.shape != (32,)
        or rotary.inv_freq.dtype != mx.float32
    ):
        return None
    if _ready is None and not get_ops().nax_supported():
        _ready = False
        return None
    try:
        q, k = _normalize_and_rotate(
            query,
            key,
            q_norm.weight,
            k_norm.weight,
            q_norm.eps,
            positions[0, 0],
            rotary.inv_freq,
        )
        if _ready is None:
            mx.eval(q, k)
            logger.info("Qwen4 QSA prefill is fusing Q/K normalization and RoPE")
        _ready = True
    except RuntimeError as exc:
        _ready = False
        logger.warning("Qwen4 prefill Q/K preparation unavailable: %s", exc)
        return None
    return q, k
