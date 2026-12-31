# SPDX-License-Identifier: Apache-2.0
"""Qwen4 hyper-connection normalization, projection and stream mixing."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache, partial

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedResidual,
    Qwen4ExpRMSNorm,
    _qwen4_hyper_pointwise,
)

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, Qwen4Decode, get_context
from vllm_metal.attention.impls.qwen4_hc_decode import (
    DECODE_EPS,
    DecodeUp,
    take_transition,
    try_decode_down,
    try_decode_up,
)
from vllm_metal.attention.impls.qwen4_hc_projection import (
    _HIDDEN,
    _RANK,
    _STREAMS,
    _WIDTH,
    HCProjection,
    _unchanged,
    can_project_hc,
    has_hc_weights,
    same_bf16_bits,
    single_hc_step,
    stock_injection_gate,
    try_hc_projection,
)
from vllm_metal.attention.impls.qwen4_verify import (
    Q8_FRAGMENT_ROWS,
    Q8_TILE_ROWS,
    VerifyFusion,
    is_matrix_verify,
    is_verify_window,
)
from vllm_metal.metal import _read_v2_metal_source, get_ops

_TILE_ROWS = 4
_packed_mix = VerifyFusion("HC up projection and mix")
_decode_nax_mix = VerifyFusion("HC NAX up projection and mix")
_matrix_mix = VerifyFusion("HC matrix up projection and mix")
_prefill_mix = VerifyFusion("HC up projection and gated stream mix")
_tiled_prefill_mix = VerifyFusion("HC padded matrix and gated stream mix")
PREFILL_TILE_ROWS = 64
_decode_mix_ready: bool | None = None
_decode_norm_ready: bool | None = None
_verify_norm = VerifyFusion("HC grouped RMSNorm")
_verify_mix = VerifyFusion("HC up projection and mix")
logger = logging.getLogger(__name__)


@mx.compile
def _decode_mix(projected: mx.array, normed: mx.array) -> mx.array:
    # MLX 0.32.5 col_reduce_small adds four BF16 products left to right.
    # Split into views before sigmoid so the whole fold is pointwise.
    gates = mx.split(projected, 4, axis=-1)
    streams = mx.split(normed, 4, axis=-1)
    total = 0
    for gate, stream in zip(gates, streams, strict=True):
        total = mx.sigmoid(gate) * stream + total
    return mx.multiply(total, 0.25)


@cache
def _group_rms_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_ple_group_norm",
        input_names=["x", "weight", "eps"],
        output_names=["y"],
        source="""
            // One group per HC stream. Match MLX's four adjacent floats per
            // lane, then two simd_sum reductions and a single BF16 cast.
            const uint idx = thread_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup float partial[32];
            const float4 v = float4(((const device bfloat4*)x)[idx]);
            const float4 sq = v * v;
            const float sum = simd_sum(((sq.x + sq.y) + sq.z) + sq.w);
            if (!lane) partial[sg] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float total = simd_sum(lane < H/128 ? partial[lane] : 0.f);
            const float inv = metal::precise::rsqrt(total * (1.f/H) + eps[0]);
            const uint col = (idx * 4) % C;
            const float4 w = float4(weight[col],weight[col+1],weight[col+2],weight[col+3]);
            ((device bfloat4*)y)[idx] = bfloat4((v * inv) * (1.f + w));
        """,
    )


@contextmanager
def profile_group_norms(model: nn.Module) -> Iterator[None]:
    """Use the prefill kernel while building the dummy graph before KV binding.

    MLX-VLM materializes a full FP32 cast and square in each grouped norm.
    Their overlap with the next projection depends on Metal completion timing.
    Only swap the affected instance slots during profiling, never the class.
    """
    replaced = []
    try:
        if isinstance(model, nn.Module) and mx.default_device() == mx.gpu:
            for parent in model.modules():
                for name, norm in parent.items():
                    if type(norm) is Qwen4ExpRMSNorm and norm.group_size:
                        replaced.append((parent, name, norm))
                        parent[name] = partial(prefill_group_norm, norm)
        yield
    finally:
        for parent, name, norm in replaced:
            parent[name] = norm


def prefill_group_norm(norm, x):

    if (
        type(norm) is Qwen4ExpRMSNorm
        and norm.group_size
        and 1024 < norm.group_size <= 4096
        and norm.group_size % 128 == 0
        and x.shape[-1] % norm.group_size == 0
        and norm.weight.shape == (x.shape[-1],)
        and x.dtype == mx.bfloat16
        and x.size // norm.group_size >= 32
        and x.size < 2**32
        and mx.default_device() == mx.gpu
    ):
        return _group_rms_kernel()(
            inputs=[x, norm.weight, mx.array([norm.eps], mx.float32)],
            template=[("C", x.shape[-1]), ("H", norm.group_size)],
            grid=(x.size // 4, 1, 1),
            threadgroup=(norm.group_size // 4, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
    return norm(x)


@mx.compile
def _decode_norm(x: mx.array, weight: mx.array) -> mx.array:
    # For 2048 BF16 inputs both MLX reductions use 512 threads, four
    # consecutive FP32 squares per thread. Each stream has its own scale.
    grouped = x.reshape(-1, _HIDDEN).astype(mx.float32)
    y = mx.fast.rms_norm(grouped, None, DECODE_EPS)
    return (y.reshape(x.shape) * (1.0 + weight.astype(mx.float32))).astype(x.dtype)


def _same_bits(candidate: mx.array, reference: mx.array, name: str) -> bool:
    if same_bf16_bits(candidate, reference):
        return True
    logger.warning(
        "Qwen4 decode HC %s differs from mlx-vlm, keeping the stock path", name
    )
    return False


def _normalize_decode(
    norm: Qwen4ExpRMSNorm,
    x: mx.array,
    *,
    verify: bool = False,
    step: Qwen4Decode | None = None,
) -> mx.array:
    global _decode_norm_ready  # noqa: PLW0603
    if (
        type(norm) is not Qwen4ExpRMSNorm
        or norm.group_size != _HIDDEN
        or norm.eps != DECODE_EPS
        or norm.weight.shape != (_WIDTH,)
        or norm.weight.dtype != x.dtype
    ):
        return norm(x)
    if verify:
        return _verify_norm.run(
            x.shape[1], lambda: _decode_norm(x, norm.weight), lambda: norm(x)
        )
    enabled = step.hc_norm if step else envs.VLLM_METAL_QWEN4_HC_DECODE_NORM
    if _decode_norm_ready is False or not enabled:
        return norm(x)
    candidate = _decode_norm(x, norm.weight)
    if _decode_norm_ready is None:
        reference = norm(x)
        _decode_norm_ready = _same_bits(candidate, reference, "grouped RMSNorm")
        if not _decode_norm_ready:
            return reference
    return candidate


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qwen4_c4_affine8_hc_up_mix",
        input_names=["low", "normed", "weights", "scales", "biases"],
        output_names=["mixed"],
        source=_read_v2_metal_source("qwen4_hc_up_mix.metal"),
    )


@cache
def _verify_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_verify_up_mix",
        header=_read_v2_metal_source("qwen4_moe_decode_qmv.metal"),
        input_names=["low", "normed", "weights", "scales", "biases"],
        output_names=["mixed"],
        source=_read_v2_metal_source("qwen4_hc_verify_up_mix.metal"),
    )


def _verify_up_mix(linear, low, normed):
    rows = low.shape[1]
    return _verify_kernel()(
        inputs=[low, normed, linear["weight"], linear["scales"], linear["biases"]],
        template=[("Rows", rows)],
        grid=(32 * _HIDDEN, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, rows, _HIDDEN)],
        output_dtypes=[low.dtype],
    )[0]


def _matrix_hc(ctx, x):
    return (
        is_matrix_verify(ctx, x, PREFILL_TILE_ROWS)
        and x.shape == (1, ctx.num_decode_tokens, _WIDTH)
        and envs.VLLM_METAL_QWEN4_VERIFY_HC_FUSED
    )


def _verify_hc(ctx, x):
    if ctx is not None and (policy := ctx.qwen4_verify_policy) is not None:
        return policy.fuse_hc and policy.matches(x, _WIDTH)
    return (
        ctx is not None
        and x.shape == (1, ctx.num_decode_tokens, _WIDTH)
        and x.dtype == mx.bfloat16
        and (is_verify_window(ctx, x) or ctx.is_qwen4_hc_batch)
        and envs.VLLM_METAL_QWEN4_VERIFY_HC_FUSED
        and mx.default_device() == mx.gpu
    )


def supports_hc_up_mix(linear: nn.Module) -> bool:
    return has_hc_weights(linear, _WIDTH, _RANK)


_interleaved_mix = VerifyFusion("interleaved HC NAX")


@cache
def _interleaved_mix_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_interleaved_up_mix",
        input_names=["low", "weights", "scales", "biases", "streams"],
        output_names=["mixed"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source=_read_v2_metal_source("qwen4_hc_interleaved_up_mix.metal"),
    )


def _interleaved_up_mix(linear, low, normed):
    # One 16 x 32 fragment covers eight channels across four streams.
    # The last eight rows are predicated for partially occupied tiles.
    assert low.shape[1] >= Q8_TILE_ROWS
    return _interleaved_mix_kernel()(
        inputs=[low, linear.weight, linear.scales, linear.biases, normed],
        template=[("Full", low.shape[1] % 16 == 0)],
        grid=(_WIDTH, (low.shape[1] + 15) // 16, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, low.shape[1], _HIDDEN)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _wide_up_mix(linear, low, normed):
    rows = low.shape[1]
    # Four 64-value groups per stream, four streams per output channel.
    lanes = (_RANK // 64) * _STREAMS
    tile = 8 if rows % 8 == 0 else _TILE_ROWS
    return _kernel()(
        inputs=[low, normed, linear.weight, linear.scales, linear.biases],
        template=[("T", low.dtype), ("Rows", tile), ("Full", rows % tile == 0)],
        grid=(lanes * _HIDDEN, (rows + tile - 1) // tile, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, rows, _HIDDEN)],
        output_dtypes=[low.dtype],
    )[0]


def _matrix_up(projected_rows: int) -> bool:
    return (
        projected_rows >= Q8_TILE_ROWS
        and not envs.VLLM_METAL_DISABLE_NAX
        and get_ops().nax_supported()
    )


@cache
def _batch_mix(width: int, nax: bool) -> VerifyFusion:
    # The reference projects one depth at a time. Equal packed row counts
    # can have different reductions when the window widths differ.
    return VerifyFusion(f"HC packed up projection and mix (depths={width}, nax={nax})")


def try_hc_up_mix(
    linear: nn.Module, low: mx.array, normed: mx.array
) -> mx.array | None:
    # MLX can change reduction order with batch shape. Check each width
    # against the actual projection before reusing the tiled implementation.
    if (
        mx.default_device() != mx.gpu
        or linear.training
        or low.ndim != 3
        or low.shape[0] != 1
        or low.shape[1] < 1
        or low.shape[2] != _RANK
        or normed.shape != (1, low.shape[1], _WIDTH)
        or low.dtype != mx.bfloat16
        or normed.dtype != low.dtype
    ):
        return None
    rows = low.shape[1]
    # For the aligned affine8 HC projection MLX switches from qmv_wide
    # to a matrix reduction at half a fragment. Never reuse a vector
    # qualification for NAX, or a verification result for plain decode.
    use_nax = _matrix_up(rows)
    check = _decode_nax_mix if use_nax else _packed_mix
    if check.ready.get(rows) is False:
        return None
    project = _interleaved_up_mix if use_nax else _wide_up_mix

    def reference():
        _, mix, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
        return mix(linear(low), normed)

    return check.run(
        rows, lambda: project(linear, low, normed), reference, phase="decode"
    )


def _pure_decode(ctx: PagedAttentionContext, hidden: mx.array, rows: int) -> bool:
    return (
        ctx.is_text_decode_batch(rows)
        and hidden.shape == (1, rows, _WIDTH)
        and hidden.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


def hc_rows_eligible(
    ctx: PagedAttentionContext | None,
    hidden: mx.array,
    *,
    allow_decode: bool = False,
) -> bool:
    """Eligibility for prefill up/mix and residual fusion."""
    if ctx is None or not ctx.cu_seqlens:
        return False
    if (step := ctx.qwen4_decode) is not None:
        return (
            allow_decode
            and step.mixed_hc
            and hidden.shape == (1, 1, _WIDTH)
            and hidden.dtype == mx.bfloat16
        )
    decode_rows = ctx.num_decode_tokens
    if (policy := ctx.qwen4_verify_policy) is not None:
        return allow_decode and policy.mixed_hc and policy.matches(hidden, _WIDTH)
    enabled = (
        envs.VLLM_METAL_QWEN4_MIXED_HC
        if decode_rows
        else envs.VLLM_METAL_QWEN4_PREFILL_HC
    )
    if allow_decode and decode_rows > 1 and _pure_decode(ctx, hidden, decode_rows):
        return (
            enabled
            and not envs.VLLM_METAL_DISABLE_NAX
            and not ctx.qwen4_final_tail_rows
        )
    single = (
        allow_decode
        # One-row decode is the same packed shape with or without MTP; the
        # two- and three-row windows require the native drafter.
        and (ctx.qwen4_mtp_max_seqs > 0 or decode_rows == 1)
        and single_hc_step(ctx)
    )
    verify_batch = allow_decode and ctx.is_qwen4_hc_batch
    return (
        enabled
        and (single or verify_batch or ctx.has_text_prefill_suffix)
        and not envs.VLLM_METAL_DISABLE_NAX
        and not ctx.all_rows_consumed
        and ctx.segment_positions is None
        and hidden.shape == (1, ctx.cu_seqlens[-1], _WIDTH)
        and hidden.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    )


@cache
def _prefill_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_stream_rows",
        input_names=["low", "w", "s", "b", "x"],
        output_names=["mixed"],
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source=_read_v2_metal_source("qwen4_hc_prefill.metal"),
    )


def _prefill_up_mix(linear, low, normed):
    rows = normed.shape[1]
    (mixed,) = _prefill_kernel()(
        inputs=[low, linear.weight, linear.scales, linear.biases, normed],
        template=[("MT", 1)],
        grid=(32 * (_HIDDEN // 16), (rows + 15) // 16, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, _HIDDEN)],
        output_dtypes=[normed.dtype],
    )
    return mixed


def _try_prefill_up_mix(
    linear: nn.QuantizedLinear,
    low: mx.array,
    normed: mx.array,
    *,
    padded: bool,
    verify: bool = False,
) -> mx.array | None:
    """Run a prefill suffix or complete verification matrix. Match MLX's unsplit 64x64 affine8 QMM."""
    rows = normed.shape[1]
    # Wrapped partial tiles use a padded, gathered matrix. Other
    # tails may use a native vector reduction. A full 64x64 QMM tile has
    # the same K order at every larger M; cap the check cache accordingly.
    check = _tiled_prefill_mix if padded else _prefill_mix
    key = PREFILL_TILE_ROWS if padded else min(rows, PREFILL_TILE_ROWS + 1)
    if verify:
        check, key = _matrix_mix, rows
    ready = check.ready.get(key)
    if (
        ready is False
        or mx.default_device() != mx.gpu
        or linear.training
        or not rows
        or low.shape != (1, rows, _RANK)
        or normed.shape != (1, rows, _WIDTH)
        or low.dtype != mx.bfloat16
        or normed.dtype != low.dtype
    ):
        return None
    if ready is None and not get_ops().nax_supported():
        check.ready[key] = False
        return None

    def launch():
        return _prefill_up_mix(linear, low, normed)

    # Smaller matrix products can select a different K reduction in MLX.
    # Only replace this suffix when the first result has identical BF16 bits.
    if ready:
        return launch()

    def reference():
        from vllm_metal.attention.impls.qwen4_prefill import project_prefill_tile

        _, mix, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
        projected = project_prefill_tile(low, linear)[0] if padded else linear(low)
        return mix(projected, normed)

    return check.run(key, launch, reference, phase="verify" if verify else "prefill")


def mix_normalized(
    hc: Qwen4ExpGatedResidual,
    normed: mx.array,
    *,
    decode_rows: int,
    low: mx.array | None = None,
    step: Qwen4Decode | None = None,
) -> mx.array:
    """Mix freshly normalized streams or the previous layer's fused residual."""
    global _decode_mix_ready  # noqa: PLW0603
    activate, mix_streams, _ = _qwen4_hyper_pointwise(_STREAMS, _HIDDEN)
    if low is None:
        low = activate(hc["input_mix_weight_down"](normed))
    if decode_rows == 1 and type(hc) is FusedHCUpMix and hc._decode_up is not None:
        mixed = try_decode_up(hc, get_context(), low, normed)
        if mixed is not None:
            return mixed
    if (
        decode_rows > 1
        and type(hc) is FusedHCUpMix
        and not hc.training
        and (ctx := get_context()) is not None
        and decode_rows == ctx.num_decode_tokens
        and (_verify_hc(ctx, normed) or _matrix_hc(ctx, normed))
        and low.shape == (1, decode_rows, _RANK)
        and low.dtype == normed.dtype
    ):
        from vllm_metal.attention.impls.qwen4_prefill import _PackedProjection

        # Only replace the per-depth projection installed on this module.
        # A bare multi-row linear may select qmv_wide instead.
        wrapped = hc["input_mix_weight_up"]
        if type(wrapped) is _PackedProjection and wrapped._verify_by_depth:
            up = wrapped["inner"]
            bound = (
                ctx.qwen4_verify_policy is not None
                and up is hc._up_mix_linear
                and _unchanged(up, hc._up_mix_operands, 0)
            )
            if bound or (supports_hc_up_mix(up) and not up.training):
                # MLX projects wide windows as one matrix. Also group the
                # paired verification rows when a half tile or more is live.
                # The complete affine projection rounds decoded weights to
                # BF16, unlike applying a separate vector kernel per depth.
                if (
                    (
                        ctx.qwen4_matrix_plan.interleave_hc
                        if ctx.qwen4_matrix_plan is not None
                        else Q8_TILE_ROWS <= decode_rows <= Q8_FRAGMENT_ROWS
                    )
                    and ctx.qwen4_matrix_rows == decode_rows
                    and (ctx.verify_window_q != 3 or not ctx.is_qwen4_verify_batch)
                    and not envs.VLLM_METAL_DISABLE_NAX
                    and (
                        _interleaved_mix.ready.get(decode_rows) is not None
                        or get_ops().nax_supported()
                    )
                ):
                    return _interleaved_mix.run(
                        decode_rows,
                        lambda: _interleaved_up_mix(up, low, normed),
                        lambda: mix_streams(up(low), normed),
                        phase="verify",
                    )
                if _matrix_hc(ctx, normed):
                    mixed = _try_prefill_up_mix(
                        up, low, normed, padded=False, verify=True
                    )
                    if mixed is not None:
                        return mixed
                    return mix_streams(wrapped(low), normed)
                if ctx.qwen4_matrix_rows and not ctx.is_qwen4_verify_batch:
                    # Use the flat projection reference, never an equal-depth
                    # check cached for a different partition of the same rows.
                    mixed = try_hc_up_mix(up, low, normed)
                    return mixed if mixed is not None else mix_streams(up(low), normed)
                check, project = _verify_mix, _verify_up_mix
                if ctx.is_qwen4_verify_batch:
                    # The wrapped reference projects each depth separately.
                    # Its reduction depends on the number of rows per depth.
                    nax = _matrix_up(ctx.num_decode_requests)
                    check = _batch_mix(ctx.verify_window_q, nax)
                    project = _interleaved_up_mix if nax else _wide_up_mix
                return check.run(
                    decode_rows,
                    lambda: project(up, low, normed),
                    lambda: mix_streams(wrapped(low), normed),
                    phase="verify",
                )
    if (
        decode_rows == 1
        and normed.shape == (1, 1, _WIDTH)
        and type(hc) is FusedHCUpMix
        and not hc.training
        and normed.dtype == mx.bfloat16
        and _decode_mix_ready is not False
        and (step.compiled_hc if step else envs.VLLM_METAL_QWEN4_COMPILED_HC)
    ):
        projected = hc["input_mix_weight_up"](low)
        if projected.dtype != normed.dtype:
            return mix_streams(projected, normed)
        mixed = _decode_mix(projected, normed)
        if _decode_mix_ready is None:
            reference = mix_streams(projected, normed)
            _decode_mix_ready = _same_bits(mixed, reference, "stream mix")
            if not _decode_mix_ready:
                return reference
        return mixed
    if (
        type(hc) is FusedHCUpMix
        and not hc.training
        and (step.hc_up_mix if step else envs.VLLM_METAL_QWEN4_HC_UP_MIX)
    ):
        up = hc._up_mix_linear
        if decode_rows == normed.shape[1]:
            active = get_context()
            mixed = (
                try_hc_up_mix(up, low, normed)
                if active is not None
                and active.is_text_decode_batch(decode_rows)
                and decode_rows > 1
                else None
            )
        else:
            from vllm_metal.attention.impls.qwen4_prefill import _short_tail

            active = get_context()
            wrapped = hc.input_mix_weight_up
            padded = active is not None and _short_tail(
                active, low, getattr(wrapped, "_sparse_budget", None)
            )
            mixed = _try_prefill_up_mix(
                up, low[:, decode_rows:], normed[:, decode_rows:], padded=padded
            )
            if mixed is not None and decode_rows:
                # Keep the small decode projection independent of prefill length.
                decode = mix_streams(up(low[:, :decode_rows]), normed[:, :decode_rows])
                mixed = mx.concatenate([decode, mixed], axis=1)
        if mixed is not None:
            return mixed
    return mix_streams(hc.input_mix_weight_up(low), normed)


class FusedHCUpMix(Qwen4ExpGatedResidual):
    """Select HC kernels independently for the current packed step."""

    _hc_projection: HCProjection | None = None
    _decode_down: bool = False
    _decode_up: DecodeUp | None = None

    def __call__(self, hyper_input: mx.array):
        ctx = get_context()
        if self.training or ctx is None:
            return super().__call__(hyper_input)
        step = ctx.qwen4_decode
        if self._decode_down and ctx.is_single_text_decode:
            if "block_inject_weight" in self:
                # First layer or a PLE addition: no pending residual write.
                prepared = try_decode_down(self, ctx, hyper_input)
                if prepared is not None:
                    raw, normed, gate, low = prepared
                    mixed = mix_normalized(
                        self, normed, decode_rows=1, low=low, step=step
                    )
                    return mixed, raw, gate
            else:
                # A layer capture can call the final mixer while an attention
                # transition is pending. Only consume our own last-layer state.
                pending = ctx.qwen4_mixed_hc_transition
                if pending is not None and pending[0] is self:
                    carried = take_transition(ctx, self, hyper_input)
                    if carried is not None:
                        normed, _, low = carried
                        return mix_normalized(
                            self, normed, decode_rows=1, low=low, step=step
                        )
        normalize = (
            self._decode_up is not None or step.compiled_hc or step.hc_norm
            if step
            else ctx.is_single_text_decode
            and mx.default_device() == mx.gpu
            and (
                self._decode_up is not None
                or envs.VLLM_METAL_QWEN4_COMPILED_HC
                or envs.VLLM_METAL_QWEN4_HC_DECODE_NORM
            )
        )
        if (
            normalize
            and hyper_input.shape == (1, 1, _WIDTH)
            and hyper_input.dtype == mx.bfloat16
        ):
            normed = _normalize_decode(self["hc_norm"], hyper_input, step=step)
        elif _verify_hc(ctx, hyper_input):
            normed = _normalize_decode(self.hc_norm, hyper_input, verify=True)
        elif _matrix_hc(ctx, hyper_input):
            normed = self.hc_norm(hyper_input)
        elif (self._hc_projection is not None and can_project_hc(ctx, hyper_input)) or (
            (step.hc_up_mix if step else envs.VLLM_METAL_QWEN4_HC_UP_MIX)
            and (
                hc_rows_eligible(ctx, hyper_input)
                or (
                    "block_inject_weight" in self
                    and ctx.num_decode_tokens > 1
                    and _pure_decode(ctx, hyper_input, ctx.num_decode_tokens)
                )
            )
        ):
            normed = (
                prefill_group_norm(self.hc_norm, hyper_input)
                if not ctx.num_decode_requests
                else self.hc_norm(hyper_input)
            )
        else:
            return super().__call__(hyper_input)
        low, gate = try_hc_projection(self, normed, ctx) or (None, None)
        mixed = mix_normalized(
            self, normed, decode_rows=ctx.num_decode_tokens, low=low, step=step
        )
        if "block_inject_weight" not in self:
            return mixed
        if gate is None:
            gate = stock_injection_gate(self, normed)
        return mixed, hyper_input, gate
