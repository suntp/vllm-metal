# SPDX-License-Identifier: Apache-2.0
"""Prepare projected Qwen4 text queries and keys with MLX's FP32 row reduction."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpRMSNorm

from vllm_metal import envs
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)
_ready: bool | None = None
_decode_ready: bool | None = None
_verify_qk = VerifyFusion("QSA Q/K norm and RoPE")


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


def _supports_text_qk(
    inner: Qwen4ExpAttention, query: mx.array, key: mx.array, positions: mx.array
) -> bool:
    rows = query.shape[1]
    if (
        envs.VLLM_METAL_DISABLE_NAX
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
        return False
    q_norm, k_norm = inner.q_norm, inner.k_norm
    rotary = inner.rotary_emb
    return (
        type(q_norm) is Qwen4ExpRMSNorm
        and type(k_norm) is Qwen4ExpRMSNorm
        and q_norm.group_size is k_norm.group_size is None
        and q_norm.eps == k_norm.eps
        and q_norm.weight.shape == k_norm.weight.shape == (256,)
        and q_norm.weight.dtype == k_norm.weight.dtype == query.dtype
        and rotary.dim == 64
        and rotary.pairing == "half_split"
        and rotary.fused_apply
        and rotary.attention_scaling == 1.0
        and rotary.inv_freq.shape == (32,)
        and rotary.inv_freq.dtype == mx.float32
    )


def _text_qk(inner, query, key, positions):
    return _normalize_and_rotate(
        query,
        key,
        inner.q_norm.weight,
        inner.k_norm.weight,
        inner.q_norm.eps,
        positions[0, 0],
        inner.rotary_emb.inv_freq,
    )


def try_decode_qk(
    inner: Qwen4ExpAttention,
    query: mx.array,
    key: mx.array,
    value: mx.array,
    positions: mx.array,
    *,
    verify: bool = False,
) -> tuple[mx.array, mx.array] | None:
    """Reuse the text kernel with independent checks for each decode width."""
    global _decode_ready  # noqa: PLW0603
    if verify:
        rows = query.shape[1]
        if (
            rows not in (2, 3)
            or _verify_qk.ready.get(rows) is False
            or not _supports_text_qk(inner, query, key, positions)
        ):
            return None
        if _verify_qk.ready.get(rows):
            return _text_qk(inner, query, key, positions)
        try:
            supported = get_ops().nax_supported()
        except RuntimeError as exc:
            logger.warning("Qwen4 verify Q/K capability check failed: %s", exc)
            supported = False
        if not supported:
            _verify_qk.ready[rows] = False
            return None
        return _verify_qk.run(
            rows,
            lambda: _text_qk(inner, query, key, positions),
            lambda: inner._prepare_projected_qkv(
                query, key, value, None, positions, None, None
            )[:2],
        )
    if (
        _decode_ready is False
        or query.shape[1] != 1
        or not envs.VLLM_METAL_QWEN4_QSA_DECODE_QK
        or not _supports_text_qk(inner, query, key, positions)
    ):
        return None
    if _decode_ready:
        return _text_qk(inner, query, key, positions)
    if not get_ops().nax_supported():
        _decode_ready = False
        return None
    # Check the installed singleton reduction and MRoPE before trusting it.
    ref_q, ref_k, *_ = inner._prepare_projected_qkv(
        query, key, value, None, positions, None, None
    )
    try:
        q, k = _text_qk(inner, query, key, positions)
        matches = mx.array_equal(
            q.view(mx.uint16), ref_q.view(mx.uint16)
        ) & mx.array_equal(k.view(mx.uint16), ref_k.view(mx.uint16))
        _decode_ready = bool(matches.item())
    except RuntimeError as exc:
        _decode_ready = False
        logger.warning("Qwen4 decode Q/K preparation unavailable: %s", exc)
        return None
    if not _decode_ready:
        logger.warning("Qwen4 decode Q/K differs from mlx-vlm, keeping the stock path")
        return None
    return q, k


def try_prefill_qk(
    inner: Qwen4ExpAttention, query: mx.array, key: mx.array, positions: mx.array
) -> tuple[mx.array, mx.array] | None:
    """Normalize and rotate one ordinary text segment using its absolute positions."""
    global _ready  # noqa: PLW0603
    if (
        not 2048 <= query.shape[1] <= 8192
        or _ready is False
        or not envs.VLLM_METAL_QWEN4_QK_FUSION
        or not _supports_text_qk(inner, query, key, positions)
    ):
        return None
    if _ready is None and not get_ops().nax_supported():
        _ready = False
        return None
    try:
        q, k = _text_qk(inner, query, key, positions)
        if _ready is None:
            mx.eval(q, k)
            logger.info("Qwen4 QSA prefill is fusing Q/K normalization and RoPE")
        _ready = True
    except RuntimeError as exc:
        _ready = False
        logger.warning("Qwen4 prefill Q/K preparation unavailable: %s", exc)
        return None
    return q, k
