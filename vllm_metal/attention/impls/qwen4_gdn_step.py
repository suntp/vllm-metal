# SPDX-License-Identifier: Apache-2.0
"""Qwen4 single-step and paired GDN state replay."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, partial

import mlx.core as mx

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import CacheViews
from vllm_metal.attention.impls.gdn_lazy import (
    GDNLazyKernels,
    _norm_eps,
    _prework_weight,
    _single_decode_indices,
    _single_decode_state,
)
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source, get_ops

_capture_pair = VerifyFusion("GDN pair capture")
_resume_pair = VerifyFusion("GDN pair resume")
_select_pair = VerifyFusion("GDN pair selection")


@cache
def _all_accepted(n: int) -> mx.array:
    return mx.full((n,), 2, mx.int32)


_REPLAY_UPDATE = """
inline float replay_gdn(float state, float decay, float key, float delta) {
    return fma(key, delta, state * decay);
}
"""


@cache
def _finish_pair():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_finish_pair",
        input_names=["first", "k", "g", "delta", "keep"],
        output_names=["state"],
        header=_REPLAY_UPDATE,
        source="""
            const uint req = thread_position_in_grid.y;
            const uint elem = thread_position_in_grid.x;
            const uint idx = req * 32 * 128 * 128 + elem;
            const uint hv = elem / (128 * 128);
            const uint row = req * 2 + 1;
            float value = first[idx];
            if (keep[req] == 2) {
                value = replay_gdn(value, g[row * 32 + hv],
                    float(k[(row * 16 + hv / 2) * 128 + elem % 128]),
                    delta[idx / 128]);
            }
            state[idx] = value;
        """,
    )


@dataclass(frozen=True, slots=True)
class PairReplay:
    """One solved rank-one update from a compact two-token window."""

    first: mx.array
    k: mx.array
    g: mx.array
    delta: mx.array
    keep: mx.array

    @property
    def inputs(self) -> list[mx.array]:
        return [self.first, self.k, self.g, self.delta, self.keep]

    def resolve(self) -> mx.array:
        # A checkpoint, a changed row order or a different kernel can still
        # consume the normal contiguous state. No owner points at paged data.
        return _finish_pair()(
            inputs=self.inputs,
            grid=(32 * 128 * 128, self.first.shape[0], 1),
            threadgroup=(256, 1, 1),
            output_shapes=[self.first.shape],
            output_dtypes=[mx.float32],
        )[0]


@cache
def _step_kernel(
    single: bool,
    defer: bool,
    resume: bool,
    fused_gate: bool = False,
):
    return GDNLazyKernels._make_kernel(
        ("qwen4_gdn_single" if single else "qwen4_gdn_verify_pair")
        + ("_defer" if defer else "")
        + ("_resume" if resume else "")
        + ("_gate8" if fused_gate else ""),
        [
            "input",
            "z",
            *(
                ["hidden", "a_w", "a_s", "a_b", "b_w", "b_s", "b_b"]
                if fused_gate
                else ["a", "b"]
            ),
            "weights",
            "weight",
            "eps",
            "a_log",
            "dt_bias",
            "state_in",
            "conv_state_in",
            *([] if fused_gate else ["slot_mapping"]),
        ]
        + (["prev_k", "prev_g", "prev_delta", "prev_keep"] if resume else []),
        ["out", "state_out", "conv_state_out"]
        + ([] if single else ["q_out", "k_out", "v_out", "g", "beta"])
        + (["saved_delta"] if defer else []),
        ("#define SINGLE_ROW 1\n" if single else "")
        + ("#define DEFER_PAIR 1\n" if defer else "")
        + ("#define RESUME_PAIR 1\n" if resume else "")
        + ("#define PAIR_GATE_Q8 1\n" if fused_gate else "")
        + _read_v2_metal_source("qwen4_gdn_verify_pair.metal"),
        header=_read_v2_metal_source("qwen4_gdn_common.metal")
        + "\n"
        + _read_v2_metal_source("qwen4_gdn_gates.metal")
        + (_REPLAY_UPDATE if resume else ""),
    )


@cache
def _step_launch(
    n: int,
    compact: bool,
    single: bool,
    *,
    defer: bool = False,
    resume: bool = False,
    fused_gate: bool = False,
):
    steps = 1 if single else 2
    rows = n * steps
    dtype = mx.bfloat16
    return partial(
        _step_kernel(single, defer, resume, fused_gate),
        template=[("T", dtype), ("HK", 16), ("HV", 32), ("STEPS", steps)],
        compact_decode=compact,
        grid=(512 * 32, n, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[
            (1, rows, 4096),
            (n, 32, 128, 128),
            (n, 3, 8192),
        ]
        + (
            []
            if single
            else [
                (1, rows, 16, 128),
                (1, rows, 16, 128),
                (1, rows, 32, 128),
                (1, rows, 32),
                (1, rows, 32),
            ]
        )
        + ([(n, 32, 128)] if defer else []),
        output_dtypes=[dtype, mx.float32, dtype]
        + ([] if single else [dtype, dtype, dtype, mx.float32, dtype])
        + ([mx.float32] if defer else []),
    )


def _step_weights(inner):
    """Retain invariant step operands, never activations or cache views."""
    cached = inner.__dict__.get("_gdn_step_weights")
    if cached is not None:
        bindings, operands = cached
        if bindings.matches(inner):
            return operands
        del inner.__dict__["_gdn_step_weights"]
    if (
        inner.A_log.shape != (32,)
        or inner.dt_bias.shape != (32,)
        or inner.dt_bias.dtype != mx.bfloat16
        or inner.A_log.dtype not in (mx.bfloat16, mx.float32)
    ):
        return None
    weight = _prework_weight(inner, 8192, mx.bfloat16, False)
    if weight is None:
        return None
    operands = (
        weight,
        inner.norm.weight,
        _norm_eps(inner.norm.eps),
        inner.A_log,
        inner.dt_bias,
    )
    bindings = get_ops().ModuleBindings(inner, [inner.conv1d, inner.norm])
    object.__setattr__(inner, "_gdn_step_weights", (bindings, operands))
    return operands


_pair_project = VerifyFusion("pair gate projection and state")
_pair_project_resume = VerifyFusion("pair gate projection and resumed state")


def _compact_pair_step(n, inputs, previous, fused=None):
    # A new launch and a launch resuming a previous update have distinct
    # kernel signatures. Compare each against the regular two-token path.
    check = _capture_pair if previous is None else _resume_pair
    replay = None

    def candidate():
        nonlocal replay
        args = inputs
        if previous is not None:
            # Replace only state_in. The convolution tail is already selected.
            args = [*inputs[:-3], previous.first, *inputs[-2:], *previous.inputs[1:]]

        def run():
            return tuple(
                _step_launch(n, False, False, defer=True, resume=previous is not None)(
                    inputs=args
                )
            )

        def combined():
            # Only identity slots reach this path. Drop the mapping before
            # the optional resume operands to fit Metal's 31 buffer slots.
            mapping = len(inputs) - 1
            packed = [*args[:2], *fused, *args[4:mapping], *args[mapping + 1 :]]
            return tuple(
                _step_launch(
                    n,
                    False,
                    False,
                    defer=True,
                    resume=previous is not None,
                    fused_gate=True,
                )(inputs=packed)
            )

        project = _pair_project if previous is None else _pair_project_resume
        values = (
            run() if fused is None else project.run(2 * n, combined, run, phase="GDN")
        )
        out, first, tails, q, k, v, g, beta, delta = values
        replay = PairReplay(first, k, g, delta, _all_accepted(n))
        return out, replay.resolve(), tails, q, k, v, g, beta

    values = check.run(
        2 * n,
        candidate,
        lambda: tuple(_step_launch(n, False, False)(inputs=inputs)),
        phase="verify",
    )
    return values, replay if check.ready[2 * n] else None


def _pair_gate_inputs(inner, hidden):
    """Use the two live affine views without constructing a joint weight bank."""
    from vllm_metal.attention.impls.qwen4_hc_projection import has_hc_weights
    from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection

    gates = (_unwrap_projection(inner.in_proj_a), _unwrap_projection(inner.in_proj_b))
    if not all(
        has_hc_weights(layer, 32, 2048) and not layer.training for layer in gates
    ):
        return None
    return [
        hidden,
        *(layer[key] for layer in gates for key in ("weight", "scales", "biases")),
    ]


def qwen4_gdn_step(
    inner,
    pool: PagedStateCache,
    idx: int,
    slots: list[int],
    mixed: mx.array,
    z: mx.array,
    a: mx.array,
    b: mx.array,
    *,
    single: bool,
    hidden: mx.array | None = None,
) -> tuple[mx.array, ...] | None:
    """Stage compact updates and retain rollback inputs only for two-row verification."""
    n = len(slots)
    rows = 1 if single else n * 2
    dtype = mx.bfloat16
    if not (
        mixed.shape == (1, rows, 8192)
        and z.size == rows * 4096
        and a.shape == b.shape == (1, rows, 32)
        and mixed.dtype == z.dtype == a.dtype == b.dtype == dtype
    ):
        return None
    weights = _step_weights(inner)
    if weights is None:
        return None
    if single:
        assert n == 1
        state = _single_decode_state(pool, idx, slots, conv=False)
        conv = _single_decode_state(pool, idx, slots, conv=True)
        _, offset = _single_decode_indices(1)
        compact = True
    else:
        pool.apply_pending_conv_state(idx)
        pool.apply_pending_recurrent_state(idx)
        conv = pool.conv_states
        state = pool.recurrent_states
        compact = (
            n == 1 and isinstance(state, CacheViews) and isinstance(conv, CacheViews)
        )
        if compact:
            slot = slots[0]
            state = state.block_range(idx, slot, slot + 1)
            conv = conv.block_range(idx, slot, slot + 1)
            _, offset = _single_decode_indices(2)
        else:
            state = state[idx]
            conv = conv[idx]
            offset = mx.array(slots, dtype=mx.int32)
    if (
        state.dtype != mx.float32
        or conv.dtype != dtype
        or state.shape[1:] != (32, 128, 128)
        or conv.shape[1:] != (3, 8192)
    ):
        return None
    inputs = [mixed, z, a, b, *weights, state, conv, offset]
    replay = None
    if (
        not single
        and n > 1
        and pool.input_replay is not None
        and slots == list(range(n))
        and _capture_pair.ready.get(rows) is not False
        and _resume_pair.ready.get(rows) is not False
        and _select_pair.ready.get(rows) is not False
    ):
        fused = None
        if (
            hidden is not None
            and hidden.shape == (1, rows, 2048)
            and hidden.dtype == dtype
        ):
            fused = _pair_gate_inputs(inner, hidden)
        values, replay = _compact_pair_step(
            n, inputs, pool.input_replay.get(idx), fused
        )
    else:
        values = _step_launch(n, compact, single)(inputs=inputs)
    out, states, tails, *rollback = values
    if single:
        pool.clear_pending_conv_state(idx)
        pool.clear_pending_recurrent_state(idx)
    pool.set_pending_conv_state(idx, slots, tails)
    pool.set_pending_recurrent_state(idx, slots, states, replay=replay)
    return (out, *rollback)
