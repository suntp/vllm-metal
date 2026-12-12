# SPDX-License-Identifier: Apache-2.0
"""One-row Qwen4 HC kernels, including the final mixer before the LM head."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm, _qwen4_hyper_pointwise

from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.qwen4_hc_projection import (
    _HIDDEN,
    _PARAMETERS,
    _RANK,
    _STREAMS,
    _WIDTH,
    _unchanged,
    stock_injection_gate,
)
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source

_FULL = (1, 1, _WIDTH)
_BRANCH = (1, 1, _HIDDEN)
_GATE = (1, 1, _STREAMS)
_LOW = (1, 1, _RANK)
DECODE_EPS = 1e-6
_down_checks = {
    (False, True): VerifyFusion("HC norm, down and injection"),
    (True, True): VerifyFusion("HC write, norm, down and injection"),
    (True, False): VerifyFusion("HC final write, norm and down"),
}
_up_check = VerifyFusion("HC up projection and mix")


class DecodeUp(NamedTuple):
    wrapper: nn.Module
    linear: nn.QuantizedLinear
    operands: tuple[mx.array, ...]

    @classmethod
    def bind(cls, wrapper: nn.Module, linear: nn.QuantizedLinear) -> DecodeUp:
        return cls(wrapper, linear, tuple(linear[k] for k in _PARAMETERS))

    def matches(self, hc) -> bool:
        return (
            hc.get("input_mix_weight_up") is self.wrapper
            and self.wrapper.get("inner") is self.linear
            and self.wrapper._verify_by_depth
            and _unchanged(self.linear, self.operands, 0)
        )


def has_hc_norm(hc) -> bool:
    norm = hc.get("hc_norm")
    return (
        type(norm) is Qwen4ExpRMSNorm
        and norm.group_size == _HIDDEN
        and hc.hidden_size == _HIDDEN
        and hc.hc_count == _STREAMS
        and norm["weight"].shape == (_WIDTH,)
        and norm["weight"].dtype == mx.bfloat16
    )


def _eligible(ctx: PagedAttentionContext | None, hc, x: mx.array) -> bool:
    return (
        ctx is not None
        and ctx.is_single_text_decode
        and not ctx.qwen4_final_tail_rows
        and not hc.training
        and x.shape == _FULL
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


@cache
def epsilon(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


def write_residual(residual: mx.array, branch: mx.array, gate: mx.array) -> mx.array:
    injection = branch[..., None, :] * gate[..., None]
    return residual + injection.reshape(residual.shape)


def take_transition(ctx, hc, hidden):
    pending = ctx.qwen4_mixed_hc_transition
    ctx.qwen4_mixed_hc_transition = None
    if pending is not None and pending[0] is hc and pending[1] is hidden:
        return pending[2:]
    return None


@cache
def _down_kernel(write: bool, inject: bool):
    names = ["residual", "eps", "norm_weight", "down_w", "down_s", "down_b"]
    outputs = ["normed", "low"]
    shapes = [_FULL, _LOW]
    defines = "#define HC_DECODE_DOWN\n"
    if inject:
        names.extend(["weights", "scales", "biases"])
        outputs.append("injection")
        shapes.append(_GATE)
    else:
        defines += "#define HC_FINAL\n"
    if write:
        names.extend(["branch", "previous_gate"])
        outputs.append("written")
        shapes.append(_FULL)
    else:
        defines += "#define HC_NO_WRITE\n"
    kernel = mx.fast.metal_kernel(
        name=f"qwen4_hc_decode_down_{int(write)}_{int(inject)}",
        input_names=names,
        output_names=outputs,
        header=defines + _read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_norm_inject.metal"),
        compile_options={"math_mode": "safe"},
    )
    # One output per SIMD group, 16 groups per tile, plus the four gates.
    return kernel, {
        "template": [("T", mx.bfloat16), ("RANK", _RANK), ("GATHER_INJECT", False)],
        "grid": (512 * (_RANK // 16 + int(inject)), 1, 1),
        "threadgroup": (512, 1, 1),
        "output_shapes": shapes,
        "output_dtypes": [mx.bfloat16] * len(shapes),
    }


def try_decode_down(hc, ctx, residual, branch=None, gate=None):
    """Prepare the current HC or carry its normalized row and SiLU across layers."""
    plan = hc._hc_projection
    if not hc._decode_down or plan is None or not _eligible(ctx, hc, residual):
        return None
    assert ctx is not None
    write = branch is not None
    inject = plan.inject is not None
    check = _down_checks.get((write, inject))
    if (
        check is None
        or check.ready.get(1) is False
        or not plan.matches(hc, fast_host=ctx.qwen4_decode is not None)
        or not has_hc_norm(hc)
        or hc["hc_norm"].eps != DECODE_EPS
        or (write and (branch.shape != _BRANCH or branch.dtype != mx.bfloat16))
        or (
            write and (gate is None or gate.shape != _GATE or gate.dtype != mx.bfloat16)
        )
    ):
        return None
    norm = hc["hc_norm"]

    def fused():
        kernel, spec = _down_kernel(write, inject)
        inputs = [residual, epsilon(DECODE_EPS), norm["weight"], *plan.operands]
        if write:
            inputs.extend((branch, gate))
        return tuple(kernel(inputs=inputs, **spec))

    def reference():
        raw = write_residual(residual, branch, gate) if write else residual
        normalized = norm(raw)
        activate, _, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
        values = [normalized, activate(plan.wrapper(normalized))]
        if inject:
            values.append(stock_injection_gate(hc, normalized))
        if write:
            values.append(raw)
        return tuple(values)

    result = check.run(1, fused, reference)
    raw = result[-1] if write else residual
    return raw, result[0], result[2] if inject else None, result[1]


@cache
def _up_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_decode_up_mix",
        input_names=["low", "normed", "weights", "scales", "biases"],
        output_names=["mixed"],
        header=_read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_decode_up_mix.metal"),
        compile_options={"math_mode": "safe"},
    )


def try_decode_up(hc, ctx, low, normed):
    plan = hc._decode_up
    if (
        plan is None
        or _up_check.ready.get(1) is False
        or not _eligible(ctx, hc, normed)
        or low.shape != _LOW
        or low.dtype != mx.bfloat16
        or not plan.matches(hc)
    ):
        return None

    def fused():
        return _up_kernel()(
            inputs=[low, normed, *plan.operands],
            grid=(32 * _HIDDEN, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[_BRANCH],
            output_dtypes=[mx.bfloat16],
        )[0]

    def reference():
        _, mix, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
        return mix(plan.wrapper(low), normed)

    return _up_check.run(1, fused, reference)
