# SPDX-License-Identifier: Apache-2.0
"""Fuse Qwen4 HC residual, normalization and injection on packed rows."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    _qwen4_hyper_pointwise,
)
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.qwen4_hc_decode import (
    epsilon,
    has_hc_norm,
    take_transition,
    try_decode_down,
    write_residual,
)
from vllm_metal.attention.impls.qwen4_hc_projection import (
    _HIDDEN,
    _STREAMS,
    _WIDTH,
    _project,
    can_project_hc,
    has_hc_weights,
    same_bf16_bits,
    stock_injection_gate,
    try_hc_projection,
)
from vllm_metal.attention.impls.qwen4_hc_up_mix import (
    FusedHCUpMix,
    hc_rows_eligible,
    mix_normalized,
)
from vllm_metal.attention.impls.qwen4_verify import (
    MIN_MATRIX_ROWS,
    Q8_FRAGMENT_ROWS,
    Q8_TILE_ROWS,
    VerifyFusion,
)
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = init_logger(__name__)
_ready: dict[int, bool] = {}


def _submits_after(index: int, count: int) -> bool:
    return index + 1 < count and (
        index < envs.VLLM_METAL_QWEN4_SUBMIT_WARMUP
        or index % envs.VLLM_METAL_QWEN4_SUBMIT_INTERVAL == 0
    )


@cache
def _kernel(merge=False):
    return mx.fast.metal_kernel(
        name="qwen4_hc_affine8_write_norm_inject" + ("_experts" if merge else ""),
        input_names=[
            "residual",
            "branch",
            "previous_gate",
            "eps",
            "norm_weight",
            "weights",
            "scales",
            "biases",
        ]
        + (["ordered", "scores", "inverse", "coeff"] if merge else []),
        output_names=["written", "normed", "injection"],
        header=("#define HC_MERGE_EXPERTS\n" if merge else "")
        + _read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_norm_inject.metal"),
        compile_options={"math_mode": "safe"},
    )


def _can_fuse(hc: Qwen4ExpGatedResidual) -> bool:
    if type(hc) not in (Qwen4ExpGatedResidual, FusedHCUpMix) or not has_hc_norm(hc):
        return False
    inject = hc.get("block_inject_weight")
    plan = hc.__dict__.get("_hc_projection")
    if plan is not None and plan.matches_injector(inject):
        return True
    return has_hc_weights(inject, _STREAMS)


def _norm_inputs(hc, fast_host):
    if fast_host:
        cached = hc.__dict__.get("_decode_norm_inputs")
        if (
            cached is not None
            and hc.hidden_size == _HIDDEN
            and hc.hc_count == _STREAMS
            and cached[0].matches(hc)
        ):
            return cached[1]
        hc.__dict__.pop("_decode_norm_inputs", None)
    if not _can_fuse(hc):
        return None
    norm, inject = hc["hc_norm"], hc["block_inject_weight"]
    inputs = (
        epsilon(norm.eps),
        norm["weight"],
        inject["weight"],
        inject["scales"],
        inject["biases"],
    )
    if fast_host:
        bindings = get_ops().ModuleBindings(hc, [norm, inject])
        object.__setattr__(hc, "_decode_norm_inputs", (bindings, inputs))
    return inputs


def _try_hc_norm_inject(
    hc, residual, branch, gate, *, fast_host=False, decode=True, experts=None
):
    if residual.ndim != 3:
        return None
    rows = residual.shape[1]
    # Keep prefill in one bucket and validate each decode width independently.
    key = rows if decode else 0
    ready = _ready.get(key)
    if (
        ready is False
        or rows == 0
        or residual.shape != (1, rows, _WIDTH)
        or branch.shape != (1, rows, _HIDDEN)
        or gate.shape != (1, rows, _STREAMS)
        or residual.dtype != mx.bfloat16
        or branch.dtype != residual.dtype
        or gate.dtype != residual.dtype
    ):
        return None
    operands = _norm_inputs(hc, fast_host)
    if operands is None:
        return None
    try:
        extra = ()
        if experts is not None and experts[0] is branch and not decode:
            _, branch, *extra = experts
        raw, normed, injection = _kernel(bool(extra))(
            inputs=[residual, branch, gate, *operands, *extra],
            template=[("T", residual.dtype), ("GATHER_INJECT", rows > 1)],
            grid=(512, 1, rows),
            threadgroup=(512, 1, 1),
            output_shapes=[residual.shape, residual.shape, gate.shape],
            output_dtypes=[residual.dtype] * 3,
        )
        if ready is None:
            mx.eval(raw, normed, injection)
    except RuntimeError as exc:
        if ready:
            raise
        _ready[key] = False
        logger.warning("Qwen4 HC uses the stock path for rows=%d: %s", rows, exc)
        return None
    if ready is None:
        if key:
            written = write_residual(residual, branch, gate)
            normalized = hc["hc_norm"](written)
            if not (
                same_bf16_bits(raw, written)
                and same_bf16_bits(normed, normalized)
                and same_bf16_bits(injection, stock_injection_gate(hc, normalized))
            ):
                _ready[key] = False
                logger.warning("Qwen4 HC fusion failed bitwise check, rows=%d", rows)
                return None
            logger.info_once("Qwen4 decode HC fusion active, rows=%d", rows)
        _ready[key] = True
        logger.info("Qwen4 HC residual, norm, and injection fusion active")
    return raw, normed, injection


def _packed_hc_eligible(ctx: PagedAttentionContext | None, hidden, input_ids) -> bool:
    return (
        input_ids is not None
        and input_ids.shape == hidden.shape[:2]
        and hc_rows_eligible(ctx, hidden, allow_decode=True)
    )


_stream_check = VerifyFusion("HC stream transition")


@cache
def _stream_norm_kernel(experts=False):
    return mx.fast.metal_kernel(
        name="qwen4_hc_expert_norm" if experts else "qwen4_hc_stream_norm",
        input_names=["residual", "branch", "gate", "eps", "weight"]
        + (["alpha", "shared"] if experts else []),
        output_names=["raw", "normed"],
        source=("#define WITH_EXPERTS\n" if experts else "")
        + _read_v2_metal_source("qwen4_hc_stream_norm.metal"),
        compile_options={"math_mode": "safe"},
    )


@cache
def _batch_gate_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_batch_gate",
        input_names=["normed", "weights", "scales", "biases"],
        output_names=["injection"],
        header=_read_v2_metal_source("qwen4_hc_qmv.metal"),
        source="""
        const uint token = threadgroup_position_in_grid.z;
        const uint stream = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        bfloat16_t value[1];
        hc_qmv<8192, true>(normed + token * 8192, weights, scales, biases, stream, lane, value);
        if (lane == 0) {
            const bfloat16_t arg = value[0] / bfloat16_t(4);
            injection[token * 4 + stream] = bfloat16_t(2) * hc_sigmoid(arg);
        }
        """,
        compile_options={"math_mode": "safe"},
    )


@cache
def _batch_low():
    return mx.fast.metal_kernel(
        name="qwen4_packed_low",
        input_names=["x", "w", "sc", "bias", "iw", "isc", "ib"],
        output_names=["low", "injection"],
        header=_read_v2_metal_source("qwen4_hc_qmv.metal"),
        source=_read_v2_metal_source("qwen4_hc_stream_low.metal"),
        compile_options={"math_mode": "safe"},
    )


@cache
def _matrix_low_kernels():
    header = _read_v2_metal_source("qwen4_hc_qmv.metal")
    project = mx.fast.metal_kernel(
        name="qwen4_hc_matrix_low",
        input_names=["x", "w", "s", "b"],
        output_names=["parts"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal") + header,
        source=_read_v2_metal_source("qwen4_hc_matrix_low.metal"),
        compile_options={"math_mode": "safe"},
    )
    finish = mx.fast.metal_kernel(
        name="qwen4_hc_matrix_finish",
        input_names=["parts"],
        output_names=["low"],
        header=header,
        source="""
        const uint i = thread_position_in_grid.x;
        float total = 0.f;
        for (uint j = 0; j < Parts; ++j)
            total += parts[j * parts_shape[1] + i];
        const bfloat v = bfloat(total) / bfloat(4);
        low[i] = v * hc_sigmoid(v);
        """,
        compile_options={"math_mode": "safe"},
    )
    # Share one launch across independent NAX stripes and gate dots.
    # The gate uses several SIMD groups per row, the projection one per stripe.
    fused = mx.fast.metal_kernel(
        name="qwen4_hc_inject_stripes",
        input_names=["x", "w", "s", "b", "iw", "isc", "ib"],
        output_names=["parts", "gate"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal") + header,
        source=(
            "#define HC_INJECT 1\n"
            "if (threadgroup_position_in_grid.x >= N * Parts / (32 * Teams)) {\n"
            + _read_v2_metal_source("qwen4_hc_parallel_inject.metal")
            + "\nreturn;\n}\n"
            + _read_v2_metal_source("qwen4_hc_matrix_low.metal")
        ),
        compile_options={"math_mode": "safe"},
    )
    return project, finish, fused


def q8_stripes(x, weight, scales, biases, parts):
    """Run one NAX tile per input stripe and group of up to 16 rows."""
    rows = x.shape[1]
    rank = weight.shape[0]
    dtype = mx.float32 if parts > 1 else x.dtype
    project = _matrix_low_kernels()[0]
    return project(
        inputs=[x, weight, scales, biases],
        template=[("Parts", parts), ("K", x.shape[2]), ("N", rank), ("Result", dtype)],
        grid=(rank * parts, (rows + 15) // 16, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(parts, rows * rank)],
        output_dtypes=[dtype],
    )[0]


def _matrix_low(x, plan, parts):
    # Match the planned contiguous K slices before rounding the activation.
    _, finish, fused = _matrix_low_kernels()
    rows = x.shape[1]
    rank = plan.operands[0].shape[0]
    spec = [("Parts", parts)]
    teams = 8
    assert rank % (teams * 32) == 0
    partial, gate = fused(
        inputs=[x, *plan.operands],
        template=[
            *spec,
            ("K", x.shape[2]),
            ("N", rank),
            ("Result", mx.float32),
            ("Teams", teams),
        ],
        grid=(
            rank * parts + 32 * teams * min(16, rows) * _STREAMS,
            (rows + 15) // 16,
            1,
        ),
        threadgroup=(32 * teams, 1, 1),
        output_shapes=[(parts, rows * rank), (1, rows, _STREAMS)],
        output_dtypes=[mx.float32, x.dtype],
    )
    low = finish(
        inputs=[partial],
        template=spec,
        grid=(rows * rank, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, rank)],
        output_dtypes=[x.dtype],
    )[0]
    return low, gate


class _TreeProjectionCheck(VerifyFusion):
    """Check residual, norm and injection exactly, then bound projection error."""

    def _consistent(self, outputs, refs):
        if refs[-1].shape[1] > Q8_FRAGMENT_ROWS:
            # Wider QMM must keep the original reduction and output bits.
            return super()._consistent(outputs, refs)
        exact = super()._consistent(outputs[:-1], refs[:-1])
        actual, expected = outputs[-1], refs[-1]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            return mx.array(False)
        # Reordering FP32 partial sums and dequantizing to BF16 inside NAX
        # both change the last rounding. Bound every row, including zero rows,
        # by one BF16 epsilon relative to its reference norm.
        y = expected.astype(mx.float32)
        delta = actual.astype(mx.float32) - y
        error = mx.sum(delta * delta, axis=-1)
        energy = mx.sum(y * y, axis=-1)
        return exact & mx.all(
            mx.isfinite(error)
            & mx.isfinite(energy)
            & (error <= mx.finfo(mx.bfloat16).eps ** 2 * energy)
        )


_matrix_check = _TreeProjectionCheck("HC matrix low")
_matrix_expert_check = _TreeProjectionCheck("expert HC matrix low")


def _paired_low(rows: int) -> bool:
    # From six rows the packed projection can use a whole matrix. Match
    # the reduction of one full MLX affine vector tile, avoiding QMM.
    return MIN_MATRIX_ROWS <= rows <= Q8_TILE_ROWS and rows % 2 == 0


_expert_check = VerifyFusion("direct expert outputs to HC")


def _stream_transition(
    hc, plan, residual, branch, gate, *, batch, experts=None, matrix_parts=0
):
    rows = residual.shape[1]
    dtype = residual.dtype
    norm = hc["hc_norm"]
    extra = []
    if experts is not None:
        branch, scale, shared = experts
        extra = [scale, shared]
    raw, normed = _stream_norm_kernel(experts is not None)(
        inputs=[residual, branch, gate, epsilon(norm.eps), norm["weight"], *extra],
        template=[("T", dtype)],
        grid=(512, _STREAMS, rows),
        threadgroup=(512, 1, 1),
        output_shapes=[residual.shape] * 2,
        output_dtypes=[dtype] * 2,
    )
    if matrix_parts:
        low, injection = _matrix_low(normed, plan, matrix_parts)
        return raw, normed, injection, low
    if batch and _paired_low(rows):
        # Share one set of dequantized weights across the entire vector
        # tile. Other even widths still use pairs without padding.
        tile = rows if rows == Q8_TILE_ROWS else 2
        low, injection = _batch_low()(
            inputs=[normed, *plan.operands],
            template=[("Rows", tile)],
            grid=(32 * (64 + _STREAMS * tile), rows // tile, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, rows, 256), gate.shape],
            output_dtypes=[dtype, dtype],
        )
        return raw, normed, injection, low
    if batch:
        (injection,) = _batch_gate_kernel()(
            inputs=[normed, *plan.operands[3:]],
            grid=(32, _STREAMS, rows),
            threadgroup=(32, 1, 1),
            output_shapes=[gate.shape],
            output_dtypes=[dtype],
        )
        return raw, normed, injection
    low, injection = _project(plan, normed, gate_ready=False, stream_gate=True)
    return raw, normed, injection, low


def _prepare_transition(ctx, hc, residual, branch, gate):
    batch = ctx.is_qwen4_hc_batch
    if (
        (
            (batch and residual.shape == (1, ctx.num_decode_tokens, _WIDTH))
            or (ctx.qwen4_verify_policy is not None and can_project_hc(ctx, residual))
        )
        and branch.shape == (1, residual.shape[1], _HIDDEN)
        and gate.shape == (1, residual.shape[1], _STREAMS)
        and branch.dtype == gate.dtype == residual.dtype == mx.bfloat16
        and type(hc) is FusedHCUpMix
        and not hc.training
        and has_hc_norm(hc)
        and (plan := hc._hc_projection) is not None
        and plan.inject is not None
        and plan.matches(hc)
    ):

        def reference():
            raw = write_residual(residual, branch, gate)
            normed = hc["hc_norm"](raw)
            injection = stock_injection_gate(hc, normed)
            if batch and not matrix and not _paired_low(residual.shape[1]):
                return raw, normed, injection
            activate, _, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
            low = activate(plan.wrapper(normed))
            return raw, normed, injection, low

        experts = None
        previous = ctx.qwen4_expert_transition
        if previous is not None:
            ctx.qwen4_expert_transition = None
            if (
                previous[0] is branch
                and previous[1].shape == previous[3].shape == branch.shape
                and previous[2].shape == (1, residual.shape[1], 1)
                and all(part.dtype == branch.dtype for part in previous)
            ):
                experts = previous[1:]
        check = _expert_check if experts is not None else _stream_check
        rows = residual.shape[1]
        matrix_check = _matrix_expert_check if experts is not None else _matrix_check
        matrix = (
            batch
            and ctx.draft_tree is not None
            and matrix_check.ready.get(rows) is not False
            and (
                ctx.qwen4_matrix_plan is not None
                or (
                    MIN_MATRIX_ROWS <= rows <= Q8_FRAGMENT_ROWS
                    and not envs.VLLM_METAL_DISABLE_NAX
                    and get_ops().nax_supported()
                )
            )
        )
        matrix_parts = 0
        if matrix:
            # The finish pass consumes FP32 partials. An unsplit projection
            # returns BF16 directly and therefore uses the ordinary path.
            selected = ctx.qwen4_matrix_plan
            matrix_parts = selected.hc_parts if selected is not None else _WIDTH // 512
            if matrix_parts == 1:
                matrix = False
                matrix_parts = 0
            else:
                check = matrix_check
        result = check.run(
            residual.shape[1],
            lambda: _stream_transition(
                hc,
                plan,
                residual,
                branch,
                gate,
                batch=batch,
                experts=experts,
                matrix_parts=matrix_parts,
            ),
            reference,
            phase="verify",
        )
        return (*result, None) if len(result) == 3 else result

    if type(hc) is FusedHCUpMix and hc._decode_down:
        prepared = try_decode_down(hc, ctx, residual, branch, gate)
        if prepared is not None:
            return prepared
    previous = ctx.qwen4_prefill_experts
    ctx.qwen4_prefill_experts = None
    base = _try_hc_norm_inject(
        hc,
        residual,
        branch,
        gate,
        fast_host=ctx.qwen4_decode is not None,
        decode=ctx.num_decode_requests == len(ctx.offsets),
        experts=previous,
    )
    return (*base, None) if base is not None else None


def _from_normalized(hc, raw, normed, gate, low=None, *, ctx=None):
    # Writeback already produced the injection gate, including carried layers.
    decode_rows = ctx.num_decode_tokens if ctx is not None else 0
    if low is None:
        low, gate = try_hc_projection(hc, normed, ctx, gate) or (None, gate)
    mixed = mix_normalized(
        hc,
        normed,
        decode_rows=decode_rows,
        low=low,
        step=ctx.qwen4_decode if ctx is not None else None,
    )
    return mixed, raw, gate


class _MixedHCDecoderLayer(Qwen4ExpDecoderLayer):
    _next_mixed_hc: Qwen4ExpGatedResidual | None = None
    _submit_after: bool = False

    def __call__(self, hidden_states, input_ids, mask, cache, position_ids):
        ctx = get_context()
        training = self.training
        if training or not _packed_hc_eligible(ctx, hidden_states, input_ids):
            out = super().__call__(hidden_states, input_ids, mask, cache, position_ids)
        else:
            assert ctx is not None
            tree = ctx.draft_tree
            prefix = getattr(tree, "prefix", None)
            if prefix is not None:
                early = prefix.run(
                    self, ctx, hidden_states, input_ids, mask, cache, position_ids
                )
                if early is not None:
                    return early
            out = self._forward(
                ctx, hidden_states, input_ids, mask, cache, position_ids
            )
        if (
            ctx is not None
            and not training
            and (
                (self._submit_after and ctx.num_decode_tokens)
                or (ctx.has_text_prefill_suffix and envs.VLLM_METAL_QWEN4_STAGED_SUBMIT)
            )
        ):
            # Same stream and dependencies; only the command-buffer boundary
            # moves, so the GPU starts while later layers are still built.
            pending = ctx.qwen4_mixed_hc_transition
            if pending is not None and pending[1] is out:
                mx.async_eval(out, *(x for x in pending[2:] if x is not None))
            else:
                mx.async_eval(out)
        # Stage the next table after the first attention submission,
        # so mapped reads do not contend with the initial CPU encoding.
        if (
            ctx is not None
            and getattr(ctx, "ple_after_lookup", None) is not None
            and not self.is_linear
            and not ctx.num_decode_requests
        ):
            launch, ctx.ple_after_lookup = ctx.ple_after_lookup, None
            launch()
        return out

    def _forward(self, ctx, hidden_states, input_ids, mask, cache, position_ids):
        if "ple" in self:
            hidden_states = hidden_states + self["ple"](
                hidden_states, input_ids, cache, mask
            )
        attn_hc = self["attn_hyper_connection"]
        carried = take_transition(ctx, attn_hc, hidden_states)
        if carried is None:
            mixed, residual, gate = attn_hc(hidden_states)
        else:
            mixed, residual, gate = _from_normalized(
                attn_hc, hidden_states, *carried, ctx=ctx
            )
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )

        tail = ctx.qwen4_final_tail_rows
        if (
            tail
            and not self.is_linear
            and not self.training
            and getattr(self.self_attn, "_sampled_prefill_tail", False)
            and residual.shape[1] > tail
            and ctx.cu_seqlens == [0, residual.shape[1]]
            and not ctx.num_decode_tokens
        ):
            result = self._feed_forward(
                ctx, residual[:, -tail:], branch[:, -tail:], gate[:, -tail:]
            )[0]
            return mx.pad(result, [(0, 0), (residual.shape[1] - tail, 0), (0, 0)])
        outputs = self._feed_forward(ctx, residual, branch, gate)
        if len(outputs) > 1:
            ctx.qwen4_mixed_hc_transition = (self._next_mixed_hc, *outputs)
        return outputs[0]

    def _feed_forward(self, ctx, residual, branch, gate):
        mlp_hc = self["mlp_hyper_connection"]
        prepared = _prepare_transition(ctx, mlp_hc, residual, branch, gate)
        if prepared is None:
            mixed, residual, gate = mlp_hc(write_residual(residual, branch, gate))
        else:
            mixed, residual, gate = _from_normalized(mlp_hc, *prepared, ctx=ctx)
        branch = self["mlp"](mixed)
        next_hc = self._next_mixed_hc
        if next_hc is not None:
            prepared = _prepare_transition(ctx, next_hc, residual, branch, gate)
            if prepared is not None:
                return prepared
        return (write_residual(residual, branch, gate),)


def install_qwen4_mixed_hc(body: Qwen4ExpModel, *, mtp: bool) -> None:
    if not (envs.VLLM_METAL_QWEN4_MIXED_HC or envs.VLLM_METAL_QWEN4_PREFILL_HC):
        return
    for layer in body.layers:
        if type(layer) is Qwen4ExpDecoderLayer and _can_fuse(
            layer.mlp_hyper_connection
        ):
            layer.__class__ = _MixedHCDecoderLayer
    for layer, following in zip(body.layers, body.layers[1:], strict=False):
        if (
            type(layer) is _MixedHCDecoderLayer
            and type(following) is _MixedHCDecoderLayer
            and "ple" not in following
            and _can_fuse(following.attn_hyper_connection)
        ):
            object.__setattr__(layer, "_next_mixed_hc", following.attn_hyper_connection)
    if (
        body.layers
        and type(body.layers[-1]) is _MixedHCDecoderLayer
        and envs.VLLM_METAL_QWEN4_HC_FINAL
        and not mtp
        and "block_inject_weight" not in body.hyper_connection_mixer
    ):
        object.__setattr__(
            body.layers[-1], "_next_mixed_hc", body.hyper_connection_mixer
        )
    if envs.VLLM_METAL_QWEN4_STAGED_SUBMIT:
        count = len(body.layers)
        for index, layer in enumerate(body.layers):
            if type(layer) is _MixedHCDecoderLayer and _submits_after(index, count):
                object.__setattr__(layer, "_submit_after", True)
