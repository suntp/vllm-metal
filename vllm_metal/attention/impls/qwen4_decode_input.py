# SPDX-License-Identifier: Apache-2.0
"""Affine Q8 input projections for Qwen4-35B attention."""

from __future__ import annotations

from itertools import accumulate
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention, Qwen4ExpGatedDeltaNet

from vllm_metal import envs
from vllm_metal.attention.impls.affine_q8_verify import project_verify_bank
from vllm_metal.attention.impls.qwen4_hc_projection import (
    _PARAMETERS,
    _unchanged,
    has_hc_weights,
)
from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import get_ops

_qsa = VerifyFusion("QSA input bank")
_gdn = VerifyFusion("GDN input bank")


class _InputBank(NamedTuple):
    arrays: tuple[mx.array, ...]
    cuts: list[int]
    views: tuple[mx.array, ...]
    bindings: Any = None

    def project(self, x: mx.array) -> tuple[mx.array, ...]:
        # MLX 0.32.5 dispatch_qmm_t: M=1, K=2048 and affine8 always use
        # qmv_fast. Each SIMD group owns four rows and every cut aligns to
        # a whole eight-row threadgroup, including the two 32-row gates.
        result = mx.quantized_matmul(
            x, *self.arrays, transpose=True, group_size=64, bits=8, mode="affine"
        )
        return tuple(mx.split(result, self.cuts, axis=-1))


def _pack(linears, widths, *, asynchronous=False) -> _InputBank:
    cuts = list(accumulate(widths[:-1]))
    arrays = tuple(
        mx.concatenate([linear[name] for linear in linears], axis=0)
        for name in _PARAMETERS
    )
    # Split::eval aliases the concatenation with a row offset. Evaluate now
    # to release the old allocations layer by layer as we rebind the views.
    columns = [mx.split(array, cuts, axis=0) for array in arrays]
    views = tuple(view for row in zip(*columns, strict=True) for view in row)
    if asynchronous:
        mx.async_eval(*views)
    else:
        mx.eval(*views)
    return _InputBank(arrays, cuts, views)


def supports_decode_input(inner: nn.Module, x: mx.array) -> bool:
    return (
        x.shape == (1, 1, 2048)
        and x.dtype == mx.bfloat16
        and not inner.training
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def try_input_bank(inner: nn.Module, x: mx.array) -> tuple[mx.array, ...] | None:
    """Project eligible decode or verify rows while preserving all wrappers."""
    if type(inner) is Qwen4ExpAttention:
        if not envs.VLLM_METAL_QWEN4_QSA_DECODE_INPUT_BANK:
            return None
        projections = (
            inner.q_proj,
            inner.k_proj,
            inner.v_proj,
            inner.indexer.index_qk_proj,
        )
        widths = (8192, 512, 512, 640)
        check = _qsa
    elif type(inner) is Qwen4ExpGatedDeltaNet:
        if not envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK:
            return None
        # mlx-vlm's _project_gates delegates singleton rows to the two
        # ordinary linears. Return a before b as required by _project_inputs.
        projections = (
            inner.in_proj_qkv,
            inner.in_proj_z,
            inner.in_proj_a,
            inner.in_proj_b,
        )
        widths = (8192, 4096, 32, 32)
        check = _gdn
    else:
        return None

    rows = x.shape[1]
    if rows != 1 and (
        rows not in (2, 3)
        or x.shape != (1, rows, 2048)
        or x.dtype != mx.bfloat16
        or inner.training
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return None
    if check.ready.get(rows) is False:
        return None
    bank = inner.__dict__.get("_decode_input_bank")
    if (
        bank is not None
        and bank.bindings is not None
        and check.ready.get(rows)
        and bank.bindings.matches(inner)
    ):
        if rows == 1:
            return bank.project(x)
        return project_verify_bank(x, bank.arrays, widths)
    linears = tuple(_unwrap_projection(p) for p in projections)
    if bank is not None:
        if all(_unchanged(p, bank.views, i * 3) for i, p in enumerate(linears)):
            if check.ready.get(rows):
                if rows == 1:
                    return bank.project(x)
                return project_verify_bank(x, bank.arrays, widths)
        else:
            # A weight reload, adapter or format change invalidates the binding.
            object.__delattr__(inner, "_decode_input_bank")
            return None
    if not all(
        has_hc_weights(p, n, 2048) and not p.training
        for p, n in zip(linears, widths, strict=True)
    ):
        return None

    def project():
        nonlocal bank
        if bank is None:
            bank = _pack(linears, widths)
        if rows == 1:
            return bank.project(x)
        return project_verify_bank(x, bank.arrays, widths)

    def stock():
        if rows != 1:
            parts = mx.split(x, rows, axis=1)
            return tuple(
                mx.concatenate([linear(row) for row in parts], axis=1)
                for linear in linears
            )
        if type(inner) is Qwen4ExpGatedDeltaNet:
            b, a = inner._project_gates(x)
            return inner.in_proj_qkv(x), inner.in_proj_z(x), a, b
        return tuple(p(x) for p in projections)

    outputs = check.run(rows, project, stock)
    if check.ready[rows] and inner.__dict__.get("_decode_input_bank") is None:
        _bind_bank(inner, projections, linears, bank, check is _qsa)
    return outputs


def _bind_bank(inner, projections, linears, bank, indexer):
    for i, linear in enumerate(linears):
        linear.__dict__.pop("_qwen4_verify_binding", None)
        for j, name in enumerate(_PARAMETERS):
            linear[name] = bank.views[3 * i + j]
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        # Track the projection wrappers too. An adapter may replace the
        # child without replacing the wrapper in the attention module.
        children = [*linears]
        children.extend(
            p for p, linear in zip(projections, linears, strict=True) if p is not linear
        )
        if indexer:
            children.append(inner.indexer)
        bank = bank._replace(bindings=get_ops().ModuleBindings(inner, children))
    # Do not register the full arrays a second time in Module.parameters().
    object.__setattr__(inner, "_decode_input_bank", bank)
    return bank


def gdn_prefill_bank(inner):
    """Share the decode layout. Keep its validation and stale-weight checks."""
    bank = inner.__dict__.get("_decode_input_bank")
    if bank is not None and bank.bindings is not None and bank.bindings.matches(inner):
        return bank
    projections = (inner.in_proj_qkv, inner.in_proj_z, inner.in_proj_a, inner.in_proj_b)
    widths = (8192, 4096, 32, 32)
    linears = tuple(_unwrap_projection(p) for p in projections)
    if bank is not None:
        # Verification caches metadata on the projections. As in decode,
        # check the live operands before discarding an unchanged packed bank.
        return (
            bank
            if all(_unchanged(p, bank.views, i * 3) for i, p in enumerate(linears))
            else None
        )
    if not all(
        has_hc_weights(p, width, 2048) and not p.training
        for p, width in zip(linears, widths, strict=True)
    ):
        return None
    return _bind_bank(
        inner, projections, linears, _pack(linears, widths, asynchronous=True), False
    )
