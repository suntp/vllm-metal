# SPDX-License-Identifier: Apache-2.0
"""Prepare projected Qwen4 text queries and keys with MLX's FP32 row reduction."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpRMSNorm

from vllm_metal import envs
from vllm_metal.attention.context import Qwen4Decode
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source, get_ops

_prefill_qk = VerifyFusion("QSA Q/K norm and RoPE")
_verify_qk = VerifyFusion("QSA Q/K norm and RoPE")
_packed_qk = VerifyFusion("QSA packed K/V and gate")


class PackedDecodeQK(NamedTuple):
    query: mx.array
    kv: mx.array
    gate: mx.array


@cache
def _qk_kernel(packed: bool = False):
    return mx.fast.metal_kernel(
        name="qwen4_qsa_packed_qk" if packed else "qwen4_qsa_prefill_qk",
        input_names=[
            "q_proj",
            "k_proj",
            "q_weight",
            "k_weight",
            "eps",
            "position_ids",
            "inv_freq",
        ]
        + (["v_proj"] if packed else []),
        output_names=["queries", "keys", "gate"] if packed else ["queries", "keys"],
        header="#define PACK_DECODE 1\n" if packed else "",
        source=_read_v2_metal_source("qwen4_qsa_qk_prefill.metal"),
        compile_options={"math_mode": "safe"},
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
    *,
    pack_value: mx.array | None = None,
) -> tuple[mx.array, mx.array] | PackedDecodeQK:
    rows = query.shape[1]
    inputs = [query, key, q_weight, k_weight, _epsilon(eps), positions, inv_freq]
    shapes: list[tuple[int, ...]] = [(1, 16, rows, 256), (1, 2, rows, 256)]
    if pack_value is not None:
        inputs.append(pack_value)
        shapes = [(rows, 16, 1, 256), (rows, 2, 512), (1, rows, 4096)]
    result = _qk_kernel(pack_value is not None)(
        inputs=inputs,
        template=[("T", query.dtype)],
        grid=(32 * 18, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=shapes,
        output_dtypes=[query.dtype] * len(shapes),
    )
    if pack_value is not None:
        return PackedDecodeQK(result[0].swapaxes(0, 2), result[1], result[2])
    return result[0], result[1]


def _supports_text_qk(
    inner: Qwen4ExpAttention,
    query: mx.array,
    key: mx.array,
    positions: mx.array,
    *,
    step: Qwen4Decode | None = None,
) -> bool:
    rows = query.shape[1]
    if (
        (step is None and envs.VLLM_METAL_DISABLE_NAX)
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
        or (
            step is None
            and (mx.default_device() != mx.gpu or not mx.metal.is_available())
        )
    ):
        return False
    if step:
        bindings = inner.__dict__.get("_decode_qk")
        if bindings is not None and bindings.matches(inner):
            return True
        inner.__dict__.pop("_decode_qk", None)
    q_norm, k_norm = inner["q_norm"], inner["k_norm"]
    rotary = inner["rotary_emb"]
    supported = (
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
    if supported and step:
        bindings = get_ops().ModuleBindings(inner, [q_norm, k_norm, rotary])
        object.__setattr__(inner, "_decode_qk", bindings)
    return supported


def _text_qk(inner, query, key, positions, *, pack_value=None):
    return _normalize_and_rotate(
        query,
        key,
        inner["q_norm"]["weight"],
        inner["k_norm"]["weight"],
        inner["q_norm"].eps,
        positions[0, 0] if pack_value is None else positions,
        inner["rotary_emb"].inv_freq,
        pack_value=pack_value,
    )


def _pack_decode(inner, query, key, value, positions) -> PackedDecodeQK:
    def stock():
        q, k, v, gate, _ = inner._prepare_projected_qkv(
            query, key, value, None, positions, None, None
        )
        return PackedDecodeQK(
            q, mx.concatenate([k, v], axis=-1)[0].transpose(1, 0, 2), gate
        )

    return _packed_qk.run(
        query.shape[1],
        lambda: _text_qk(inner, query, key, positions, pack_value=value),
        stock,
    )


def _checked_qk(check, inner, query, key, value, positions, *, width, phase):
    # A SIMD group owns an entire head and performs the same row reduction
    # at any position. No tensor-unit instructions are used here.
    if check.ready.get(width):
        return _text_qk(inner, query, key, positions)
    return check.run(
        width,
        lambda: _text_qk(inner, query, key, positions),
        lambda: inner._prepare_projected_qkv(
            query, key, value, None, positions, None, None
        )[:2],
        phase=phase,
    )


def try_decode_qk(
    inner: Qwen4ExpAttention,
    query: mx.array,
    key: mx.array,
    value: mx.array,
    positions: mx.array,
    *,
    verify: bool = False,
    step: Qwen4Decode | None = None,
    pack: bool = False,
) -> tuple[mx.array, mx.array] | PackedDecodeQK | None:
    """Reuse the text kernel with independent checks for each decode width."""
    rows = query.shape[1]
    if (
        _verify_qk.ready.get(rows) is False
        or (rows not in (2, 3) if verify else rows != 1)
        or (
            not verify
            and not (step.qsa_qk if step else envs.VLLM_METAL_QWEN4_QSA_DECODE_QK)
        )
        or not _supports_text_qk(inner, query, key, positions, step=step)
    ):
        return None
    if (
        pack
        and not verify
        and envs.VLLM_METAL_QWEN4_QSA_DECODE_PACKED_QK
        and value.shape == key.shape
        and value.dtype == key.dtype
        and _packed_qk.ready.get(1) is not False
    ):
        return _pack_decode(inner, query, key, value, positions)
    return _checked_qk(
        _verify_qk,
        inner,
        query,
        key,
        value,
        positions,
        width=rows,
        phase="verify" if verify else "decode",
    )


def try_prefill_qk(
    inner: Qwen4ExpAttention,
    query: mx.array,
    key: mx.array,
    value: mx.array,
    positions: mx.array,
) -> tuple[mx.array, mx.array] | None:
    """Normalize and rotate each ordinary text row at its absolute position."""
    if (
        query.shape[1] == 0
        or _prefill_qk.ready.get(1) is False
        or not envs.VLLM_METAL_QWEN4_QK_FUSION
        or not _supports_text_qk(inner, query, key, positions)
    ):
        return None
    return _checked_qk(
        _prefill_qk,
        inner,
        query,
        key,
        value,
        positions,
        width=1,
        phase="prefill",
    )
