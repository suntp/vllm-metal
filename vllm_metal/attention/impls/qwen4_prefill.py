# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen4 prefill reductions independent of the packed row count."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_unflatten
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpAttention,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    Qwen4ExpSparseMoeBlock,
)
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.affine_q4_moe import affine_q4_switch_glu
from vllm_metal.attention.impls.gdn_spec import is_spec_verify_batch
from vllm_metal.attention.impls.qwen4_hc_decode import DecodeUp
from vllm_metal.attention.impls.qwen4_hc_projection import prepare_hc_projection
from vllm_metal.attention.impls.qwen4_hc_up_mix import (
    PREFILL_TILE_ROWS,
    FusedHCUpMix,
    supports_hc_up_mix,
)
from vllm_metal.attention.impls.qwen4_int8 import try_int8_prefill
from vllm_metal.attention.impls.qwen4_mixed_hc import (
    install_qwen4_mixed_hc,
    q8_stripes,
)
from vllm_metal.attention.impls.qwen4_moe import (
    can_fuse_experts,
    has_affine_weights,
    install_lane_experts,
    int8_experts,
    sorted_route_threshold,
    try_fused_experts,
)
from vllm_metal.attention.impls.qwen4_moe_decode import try_fused_moe_decode
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion, is_matrix_verify
from vllm_metal.attention.impls.qwen4_verify_projection import (
    project_verify_decode_rows,
)

logger = init_logger(__name__)
_verify_experts = VerifyFusion("segmented verification experts")
_matrix_experts = VerifyFusion("segmented expert matrix")
_vector_experts = VerifyFusion("segmented expert vector")


_narrow_check = VerifyFusion("two-part narrow HC projection")


def _narrow(linear, x):
    # Match the two contiguous K partitions of the long prefill reference.
    # Their independent dot products no longer serialize on one SIMD group.
    halves = q8_stripes(x, linear.weight, linear.scales, linear.biases, 2)
    return (halves[0] + halves[1]).astype(x.dtype).reshape(1, x.shape[1], -1)


def _project_narrow_prefill(linear: nn.Module, x: mx.array) -> mx.array:
    """Keep Qwen4-35B's HC down projection on the native long-prefill path."""
    # In MLX 0.32.5, the 8192 -> 256 HC projection changes K partitions
    # below 17 or above 32 tiles of 64 rows. Match mlx-vlm's 2048-row
    # prefill while padding only the last local projection, never the cache.
    rows = x.shape[1]
    lower = 16 * PREFILL_TILE_ROWS + 1
    upper = 32 * PREFILL_TILE_ROWS
    if (
        rows > PREFILL_TILE_ROWS
        and type(linear) is nn.QuantizedLinear
        and not linear.training
        and x.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and not envs.VLLM_METAL_DISABLE_NAX
        and mx.metal.is_nax_available()
        and has_affine_weights(linear, (256, 8192), bits=8, group_size=64)
        and (ctx := get_context()) is not None
        and not ctx.num_decode_requests
        and not ctx.all_rows_consumed
    ):
        # A split into two K stripes rounds away low bits when full
        # prefill tiles become separate batches. Match the long unsplit
        # reduction there. Keep MLX's wider splits on small matrices.
        if lower <= rows <= upper:
            # At most one span can reach the two-way split range. Keep
            # adjacent short prompts on their existing two-part reduction.
            lo, hi = 0, rows
            cu = ctx.cu_seqlens
            if cu and cu[-1] == rows and len(cu) > 2:
                for lo, hi in zip(cu, cu[1:], strict=False):
                    if hi - lo >= lower:
                        break
                else:
                    return linear(x)
            main = q8_stripes(
                x[:, lo:hi], linear.weight, linear.scales, linear.biases, 1
            ).reshape(1, hi - lo, -1)
            if hi - lo == rows:
                return main
            parts = [main]
            if lo:
                parts.insert(0, _narrow(linear, x[:, :lo]))
            if hi < rows:
                parts.append(_narrow(linear, x[:, hi:]))
            return mx.concatenate(parts, axis=1)
        return linear(x)
    if lower <= rows <= upper:
        return linear(x)
    if rows > upper:
        return mx.concatenate(
            [
                _project_narrow_prefill(linear, x[:, i : i + upper])
                for i in range(0, rows, upper)
            ],
            axis=1,
        )

    def padded():
        return linear(mx.pad(x, [(0, 0), (0, lower - rows), (0, 0)]))[:, :rows]

    if (
        0 < rows <= 128
        and type(linear) is nn.QuantizedLinear
        and not linear.training
        and x.shape == (1, rows, 8192)
        and x.dtype == mx.bfloat16
        and has_affine_weights(linear, (256, 8192), bits=8, group_size=64)
        and not envs.VLLM_METAL_DISABLE_NAX
        and mx.default_device() == mx.gpu
        and mx.metal.is_nax_available()
    ):
        return _narrow_check.run(
            rows, lambda: _narrow(linear, x), padded, phase="prefill"
        )
    return padded()


def needs_sparse_tail_padding(rows: int, past: int, budget: int) -> bool:
    """Preserve the reference BF16 projection for each sparse suffix."""
    # A 64-row tile can also hold 33–63 rows, but extending the original
    # padding range changes projection rounding and even the first token.
    # Both paths can fuse after checking their own reference reduction.
    return 0 < rows <= 32 and past >= budget


def _short_tail(ctx: PagedAttentionContext, x: mx.array, budget: int | None) -> bool:
    """Only a whole packed input may be separated into decode and prefill."""
    n = ctx.num_decode_requests
    return (
        budget is not None
        and n < len(ctx.offsets)
        and n == ctx.num_decode_tokens
        and ctx.cu_seqlens is not None
        and ctx.cu_seqlens[-1] == x.shape[1]
        and ctx.segment_positions is None
        and not ctx.all_rows_consumed
        and x.dtype == mx.bfloat16
        and needs_sparse_tail_padding(x.shape[1] - n, min(ctx.offsets[n:]), budget)
    )


class _PackedProjection(nn.Module):
    """Keep decode rows on their own projection path in mixed steps."""

    _sparse_budget: int | None = None
    _keep_packed = False

    def __init__(self, inner: nn.Module, *, verify_by_depth: bool = False) -> None:
        super().__init__()
        self.inner = inner
        self._verify_by_depth = verify_by_depth

    def __call__(self, x: mx.array, *args: mx.array) -> mx.array:
        if x.ndim != 3 or x.shape[0] != 1:
            return self.inner(x, *args)
        ctx = get_context()
        # With at least one decode request a singleton cannot contain a
        # short prefill tail, even for a projection isolated from a mixed batch.
        if ctx is None or (x.shape[1] == 1 and ctx.num_decode_requests):
            return self.inner(x, *args)
        short_tail = _short_tail(ctx, x, self._sparse_budget)
        if (x.shape[1] <= 1 or self._keep_packed) and not short_tail:
            return self.inner(x, *args)
        cu = ctx.cu_seqlens
        if (
            self._verify_by_depth
            and cu is not None
            and x.shape[1] == cu[-1]
            and is_spec_verify_batch(ctx.num_decode_requests, cu)
        ):
            decode = project_verify_decode_rows(
                self.inner, x, cu, ctx.num_decode_requests
            )
            if ctx.num_decode_tokens == x.shape[1]:
                return decode
            tail = x[:, ctx.num_decode_tokens :]
            project = self.inner if tail.shape[1] == 1 else self._project_prefill
            return mx.concatenate((decode, project(tail)), axis=1)

        if ctx.num_decode_requests == len(ctx.offsets):
            return self.inner(x, *args)

        if short_tail:
            n = ctx.num_decode_tokens
            # Expert routing has its own minimum route count. Only the dense
            # projections need a tile here, including a one-row continuation.
            if args:
                suffix = self._project_prefill(x[:, n:], *(a[:, n:] for a in args))
            else:
                suffix = project_prefill_tile(x[:, n:], self)[0]
            if not n:
                return suffix
            head = (
                self.inner(x)[:, :n]
                if self._keep_packed
                else self.inner(x[:, :n], *(a[:, :n] for a in args))
            )
            return mx.concatenate([head, suffix], axis=1)

        # The runner packs decode first. QSA and PLE can already be operating
        # on a single segment, so only split a full packed tensor.
        n = ctx.num_decode_tokens
        if n and ctx.cu_seqlens and x.shape[1] == ctx.cu_seqlens[-1]:
            decode = self.inner(x[:, :n], *(a[:, :n] for a in args))
            project = self.inner if x.shape[1] - n == 1 else self._project_prefill
            prefill = project(x[:, n:], *(a[:, n:] for a in args))
            return mx.concatenate([decode, prefill], axis=1)
        return self._project_prefill(x, *args)

    def _project_prefill(self, x: mx.array, *args: mx.array) -> mx.array:
        return self.inner(x, *args)


class _PrefillLinear(_PackedProjection):
    """Keep the reduction order stable across differently packed spans."""

    def _project_prefill(self, x: mx.array) -> mx.array:
        return _project_matrix(self.inner, x)


def _project_matrix(linear: nn.Module, x: mx.array) -> mx.array:
    if linear.weight.shape[0] == 256 and x.shape[-1] == 8192:
        return _project_narrow_prefill(linear, x)

    # MLX 0.32.5 considers split-K only if two partitions fit in
    # 256 threadgroups. Above this bound direct Q8 keeps the gathered
    # reduction order and can use the pipelined NAX kernel.
    if type(linear) is nn.QuantizedLinear and x.dtype == mx.bfloat16:
        rows, width = x.shape[1:]
        outputs = linear.weight.shape[0]
        if (
            envs.VLLM_METAL_INT8_PREFILL
            and not envs.VLLM_METAL_DISABLE_NAX
            and not linear.training
            and linear.mode == "affine"
            and "bias" not in linear
            and "global_scale" not in linear
            and linear.get("biases") is not None
        ):
            result = try_int8_prefill(
                get_context(),
                x,
                linear.weight,
                linear.scales,
                linear.biases,
                bits=linear.bits,
                group_size=linear.group_size,
            )
            if result is not None:
                return result
        tiles = ((rows + 63) // 64) * (outputs // 64)
        if (
            rows > 64
            and outputs % 64 == 0
            and width % 64 == 0
            and 2 * tiles > 256
            and not linear.training
            and linear.group_size in (64, 128)
            and has_affine_weights(
                linear, (outputs, width), bits=8, group_size=linear.group_size
            )
            and not envs.VLLM_METAL_DISABLE_NAX
            and mx.default_device() == mx.gpu
            and mx.metal.is_nax_available()
        ):
            logger.info_once("Qwen4 direct prefill Q8 active: %d -> %d", width, outputs)
            return linear(x)

    # A single RHS index broadcasts the existing weights. Unlike ordinary
    # matmul, the gathered matrix kernels don't repartition K as M changes.
    rhs = mx.zeros((1,), dtype=mx.uint32)
    if isinstance(linear, nn.Linear):
        # There is just one router matrix for the whole prompt. A gathered
        # RHS selects MLX's non-NAX Steel kernel even for a single index.
        if (
            type(linear) is nn.Linear
            and not linear.training
            and x.dtype == linear.weight.dtype == mx.bfloat16
            and x.shape[1] > PREFILL_TILE_ROWS
            and not envs.VLLM_METAL_DISABLE_NAX
            and mx.default_device() == mx.gpu
            and mx.metal.is_nax_available()
            and (ctx := get_context()) is not None
            and not ctx.num_decode_requests
            and not ctx.all_rows_consumed
        ):
            return linear(x)
        return mx.gather_mm(x, linear.weight.T[None], rhs_indices=rhs)
    return mx.gather_qmm(
        x,
        linear.weight[None],
        scales=linear.scales[None],
        biases=linear.biases[None],
        rhs_indices=rhs,
        transpose=True,
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
    )


def supports_qsa_tail(attn: Qwen4ExpAttention) -> bool:
    """Restrict padding to the Qwen4-35B affine Q8 projections."""
    if (attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim) != (
        16,
        2,
        256,
    ):
        return False
    for proj in (
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.indexer.index_qk_proj,
        attn.o_proj,
    ):
        layer = proj.inner if type(proj) is _PrefillLinear else proj
        if not (
            type(layer) is nn.QuantizedLinear
            and "bias" not in layer
            and layer.mode == "affine"
            and layer.bits == 8
            and layer.group_size == 64
        ):
            return False
    return True


@cache
def _tail_check(k, n):
    return VerifyFusion(f"short Q8 projection {k} to {n}")


def project_prefill_tile(x: mx.array, *linears: nn.Module) -> tuple[mx.array, ...]:
    """Preserve the padded reference order without projecting the empty rows."""
    rows = x.shape[1]
    tile = None

    def padded(inner):
        nonlocal tile
        if tile is None:
            tile = mx.pad(x, [(0, 0), (0, PREFILL_TILE_ROWS - rows), (0, 0)])
        if type(inner) in (nn.Linear, nn.QuantizedLinear):
            y = _project_matrix(inner, tile)
        else:
            y = inner(tile)
        return y[:, :rows]

    def project(inner):
        if not (
            type(inner) is nn.QuantizedLinear
            and not inner.training
            and x.ndim == 3
            and x.shape[0] == 1
            and 0 < rows <= PREFILL_TILE_ROWS
            and x.dtype == mx.bfloat16
            and x.shape[-1] % 64 == 0
            and inner.weight.shape[0] % 32 == 0
            and has_affine_weights(
                inner, (inner.weight.shape[0], x.shape[-1]), bits=8, group_size=64
            )
            and not envs.VLLM_METAL_DISABLE_NAX
            and mx.default_device() == mx.gpu
            and mx.metal.is_nax_available()
        ):
            return padded(inner)
        n, k = inner.weight.shape[0], x.shape[-1]

        def exact():
            # Match _project_matrix's two-stripe reference for HC. Other
            # gathered projections sweep the input channels in one pass.
            if (n, k) == (256, 8192):
                return _narrow(inner, x)
            y = q8_stripes(x, inner.weight, inner.scales, inner.biases, 1)
            return y.reshape(1, rows, n)

        return _tail_check(k, n).run(
            rows, exact, lambda: padded(inner), phase="prefill"
        )

    return tuple(
        project(layer.inner if isinstance(layer, _PackedProjection) else layer)
        for layer in linears
    )


class _PrefillExperts(_PackedProjection):
    """Keep short tails on the same sorted expert matmul as a long prefill."""

    def _project_prefill(self, x: mx.array, indices: mx.array) -> mx.array:
        # MLX selects sorted gather-QMM at four routes per expert. For Qwen4
        # the 127/128 token boundary otherwise changes the experts' rounding.
        min_routes = sorted_route_threshold(self.inner.num_experts)
        if indices.size >= min_routes:
            return self.inner(x, indices)
        rows = x.shape[1]
        routes = indices.shape[-1]
        extra = (min_routes - indices.size + routes - 1) // routes
        padding = [(0, 0), (0, extra), (0, 0)]
        return self.inner(mx.pad(x, padding), mx.pad(indices, padding))[:, :rows]


def _unwrap_projection(module: nn.Module) -> nn.Module:
    # These wrappers all delegate a singleton row directly to their inner layer.
    if type(module) in (_PrefillExperts, _PrefillLinear, _PackedProjection):
        return module["inner"]
    return module


class _PrefillMoE(Qwen4ExpSparseMoeBlock):
    """Dispatch singleton decode and the routed prefill suffix independently."""

    def __call__(self, x: mx.array) -> mx.array:
        ctx = get_context()
        verify = ctx is not None and is_matrix_verify(ctx, x, PREFILL_TILE_ROWS)
        if verify and (
            not envs.VLLM_METAL_QWEN4_VERIFY_MOE_FUSED
            or x.shape[1] * self.top_k < sorted_route_threshold(self.num_experts)
        ):
            # Below the sorted gather threshold the unpadded reference uses
            # a different reduction. Skip both incompatible fused attempts.
            return super().__call__(x)
        if not verify and ctx is not None and ctx.num_decode_tokens == x.shape[1] > 0:
            decoded = try_fused_moe_decode(self, x, ctx, _unwrap_projection)
            if decoded is not None:
                return decoded
        if (
            ctx is None
            or self.training
            or self.num_experts != 256
            or self.top_k != 8
            or type(self.switch_mlp) is not _PrefillExperts
        ):
            return super().__call__(x)

        experts = self.switch_mlp.inner
        # As in Splash's two-pass plan, pay for the activation conversion
        # only when the mean expert occupancy reaches six routes.
        int8 = (
            envs.VLLM_METAL_INT8_PREFILL
            and not verify
            and not ctx.num_decode_requests
            and x.shape[1] * self.top_k >= 6 * self.num_experts
            and can_fuse_experts(experts, x, ctx, int8=True)
        )
        if not int8 and not can_fuse_experts(experts, x, ctx, verify=verify):
            return super().__call__(x)

        n = 0 if verify else ctx.num_decode_tokens
        rows = x.shape[1] - n
        # Match _PackedProjection's two possible suffix reductions. A
        # one-row continuation can still be a padded expert matrix.
        vector = rows == 1 and not _short_tail(ctx, x, self.switch_mlp._sparse_budget)
        check = _vector_experts if vector else _matrix_experts
        key = self.top_k
        if verify:
            check, key = _verify_experts, rows
        ready = check.ready.get(key)
        if ready is False and not int8:
            return super().__call__(x)

        # Keep mlx-vlm's precise softmax and unsorted top-k selection. Compute
        # the gate on the full packed input so _PrefillLinear splits it once.
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        if gates.shape != (*x.shape[:2], self.num_experts):
            return super().__call__(x)
        indices = mx.stop_gradient(
            mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        )
        scores = mx.take_along_axis(gates, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)

        if int8:
            if scores.dtype != mx.bfloat16:
                return super().__call__(x)
            parts = []
            routed = int8_experts(ctx, experts, x, indices, scores, parts)
            logger.info_once("Qwen4 INT8 routed expert Gate/Up and Down active")
        else:
            parts = (
                []
                if ready and not n and not verify and not ctx.num_decode_requests
                else None
            )
            routed = try_fused_experts(
                experts, x[:, n:], indices[:, n:], scores[:, n:], parts=parts
            )
            if routed is None:
                return super().__call__(x)
            if ready is None:
                # Verification uses the unpadded stock expert matrix, including
                # below the MLX sorted gather threshold.
                def reference():
                    project = (
                        experts
                        if vector or verify
                        else self.switch_mlp._project_prefill
                    )
                    values = project(x[:, n:], indices[:, n:])
                    return (values * scores[:, n:, :, None]).sum(axis=-2)

                candidate = routed
                routed = check.run(
                    key,
                    lambda: candidate,
                    reference,
                    phase="verify" if verify else "prefill",
                )
        if n:
            decode = experts(x[:, :n], indices[:, :n])
            decode = (decode * scores[:, :n, :, None]).sum(axis=-2)
            routed = mx.concatenate([decode, routed], axis=1)
        shared = self.shared_expert(x)
        scale = self._shared_expert_scale(x)
        result = routed + scale * shared
        if (
            parts
            and scale.shape == (*x.shape[:2], 1)
            and shared.shape == x.shape
            and shared.dtype == scale.dtype == x.dtype
        ):
            ctx.qwen4_prefill_experts = (result, shared, *parts, scale)
        return result


class _VerifyMoe(_PrefillMoE):
    """Keep the decode row shape for expert selection and projection."""

    def __call__(self, x: mx.array) -> mx.array:
        ctx = get_context()
        cu = ctx.cu_seqlens if ctx is not None else None
        call = super().__call__
        if (
            ctx is None
            or cu is None
            or len(cu) != ctx.num_decode_requests + 1
            or x.shape[1] != cu[-1]
            or (
                ctx.qwen4_verify_policy is None
                and not is_spec_verify_batch(ctx.num_decode_requests, cu)
            )
        ):
            return call(x)
        if (
            is_matrix_verify(ctx, x, PREFILL_TILE_ROWS)
            # Below the sorted gather threshold, keep packed verification.
            and x.shape[1] * self.top_k >= sorted_route_threshold(self.num_experts)
        ):
            # Use the same router and whole-matrix projection as reference().
            return call(x)
        single = ctx.num_decode_requests == 1 and x.shape[1] in (2, 3)

        def reference():
            if single:
                routed = self._route_verify_window(x)
                if routed is not None:
                    return routed
            return project_verify_decode_rows(call, x, cu, ctx.num_decode_requests)

        if not single and not (
            ctx.is_qwen4_verify_batch or ctx.qwen4_matrix_rows == x.shape[1] > 0
        ):
            return reference()

        fused = try_fused_moe_decode(
            self, x, ctx, _unwrap_projection, verify_reference=reference
        )
        return fused if fused is not None else reference()

    def _route_verify_window(self, x: mx.array) -> mx.array | None:
        # Keep the router's top-k/order and shared part on native decode shape.
        # Each selected expert can use the stock arithmetic in a shared launch.
        switch = self.switch_mlp
        if type(switch) is _PrefillExperts:
            switch = switch.inner
        # Avoid building a second router graph for an unsupported checkpoint.
        if (
            type(switch) is not SwitchGLU
            or getattr(switch.gate_proj, "bits", None) != 4
        ):
            return None

        inputs = [mx.contiguous(x[:, j : j + 1]) for j in range(x.shape[1])]
        probs = [mx.softmax(self.gate(row), axis=-1, precise=True) for row in inputs]
        topk = self.top_k
        indices = [
            mx.stop_gradient(mx.argpartition(row, kth=-topk, axis=-1)[..., -topk:])
            for row in probs
        ]
        scores = [
            mx.take_along_axis(p, i, axis=-1)
            for p, i in zip(probs, indices, strict=True)
        ]
        if self.norm_topk_prob:
            scores = [s / s.sum(axis=-1, keepdims=True) for s in scores]

        experts = affine_q4_switch_glu(switch, x, mx.concatenate(indices, axis=1))
        if experts is None:
            return None
        logger.info_once("Qwen4 MTP affine Q4 fused routed experts active")
        shared = mx.concatenate(
            [
                self._shared_expert_scale(row) * self.shared_expert(row)
                for row in inputs
            ],
            axis=1,
        )
        routed = (experts * mx.concatenate(scores, axis=1)[..., None]).sum(axis=-2)
        return routed + shared


class _FinalPrefillMoE(_VerifyMoe):
    """Compute the sampled tail while keeping the backbone's packed shape."""

    def __call__(self, x: mx.array) -> mx.array:
        ctx = get_context()
        if (
            ctx is None
            or ctx.qwen4_final_tail_rows <= 0
            or self.training
            or x.ndim != 3
            or x.shape[0] != 1
            or ctx.cu_seqlens != [0, x.shape[1]]
            or x.dtype != mx.bfloat16
        ):
            return super().__call__(x)
        tail = super().__call__(x[:, -ctx.qwen4_final_tail_rows :])
        return mx.pad(tail, [(0, 0), (x.shape[1] - tail.shape[1], 0), (0, 0)])


def install_qwen4_prefill(model: nn.Module, *, mtp: bool = False) -> None:
    """Patch only ordinary projections on the Qwen4 language backbone."""
    language = getattr(model, "language_model", model)
    body = getattr(language, "model", language)
    if not isinstance(body, Qwen4ExpModel):
        return

    last = body.layers[-1] if body.layers else None
    pad_tail = (
        last is not None
        and not last.is_linear
        and type(last.self_attn) is Qwen4ExpAttention
        and last.attn_hyper_connection.hidden_size == 2048
        and supports_qsa_tail(last.self_attn)
    )
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in body.named_modules():
        if (
            name.endswith(".switch_mlp")
            and type(module) is SwitchGLU
            and type(module.gate_proj) is QuantizedSwitchLinear
            and module.gate_proj.num_experts == module.num_experts
        ):
            replacements.append((name, _PrefillExperts(module)))
        elif (
            type(module) is nn.Linear
            and name.endswith(".mlp.gate")
            and "bias" not in module
        ):
            replacements.append((name, _PrefillLinear(module)))
        elif (
            type(module) is nn.QuantizedLinear
            and module.mode == "affine"
            and "bias" not in module
        ):
            if pad_tail and name.endswith(".ple.key_proj"):
                # PLE projects this key over the full batch. Preserve those
                # exact decode rows even when its prefill suffix is short.
                wrapped = _PackedProjection(module)
                object.__setattr__(wrapped, "_keep_packed", True)
                replacements.append((name, wrapped))
            elif name.endswith(
                (
                    ".input_mix_weight_down",
                    ".out_proj",
                    ".gate_proj",
                    ".up_proj",
                    ".k_proj",
                    ".v_proj",
                    ".value_proj",
                    ".o_proj",
                    ".index_qk_proj",
                )
            ):
                replacements.append(
                    (
                        name,
                        _PrefillLinear(
                            module,
                            verify_by_depth=name.endswith(".input_mix_weight_down"),
                        ),
                    )
                )
            elif name.endswith(
                (
                    ".in_proj_qkv",
                    ".in_proj_z",
                    ".input_mix_weight_up",
                    ".shared_expert.down_proj",
                )
            ):
                replacements.append(
                    (
                        name,
                        _PackedProjection(
                            module,
                            verify_by_depth=name.endswith(".input_mix_weight_up"),
                        ),
                    )
                )
    if replacements:
        if pad_tail and last is not None:
            indexer = last.self_attn.indexer
            budget = indexer.block_topk * indexer.compress_ratio
            for _, wrapper in replacements:
                object.__setattr__(wrapper, "_sparse_budget", budget)
        body.update_modules(tree_unflatten(replacements))
        if (
            envs.VLLM_METAL_INT8_PREFILL
            and envs.VLLM_METAL_QWEN4_MOE_PREFILL
            and not envs.VLLM_METAL_DISABLE_NAX
            and mx.default_device() == mx.gpu
            and mx.metal.is_nax_available()
        ):
            count = 0
            for layer in body.layers:
                block = layer.mlp
                if (
                    type(block) is Qwen4ExpSparseMoeBlock
                    and block.top_k == 8
                    and type(block.switch_mlp) is _PrefillExperts
                    and install_lane_experts(block.switch_mlp.inner)
                ):
                    count += 1
            if count:
                logger.info(
                    "Qwen4 shared Lane Q4 layout active on %d MoE layers", count
                )
    if (
        last is not None
        and not last.is_linear
        and type(last.self_attn) is Qwen4ExpAttention
        and type(last.mlp) is Qwen4ExpSparseMoeBlock
        and last.mlp.num_experts == 256
        and last.mlp.top_k == 8
        and last.attn_hyper_connection.hidden_size == 2048
    ):
        object.__setattr__(last.self_attn, "_sampled_prefill_tail", True)
        last.mlp.__class__ = _FinalPrefillMoE
    for layer in body.layers:
        mlp = layer.mlp
        if type(mlp) is not Qwen4ExpSparseMoeBlock:
            continue
        if mtp:
            mlp.__class__ = _VerifyMoe
        elif (
            (
                envs.VLLM_METAL_QWEN4_MOE_PREFILL
                or envs.VLLM_METAL_QWEN4_MOE_DECODE_FUSED
            )
            and mlp.num_experts == 256
            and mlp.top_k == 8
            and type(mlp.switch_mlp) is _PrefillExperts
        ):
            mlp.__class__ = _PrefillMoE
    install_qwen4_mixed_hc(body, mtp=mtp)
    if (
        envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK
        and not envs.VLLM_METAL_DISABLE_NAX
        and mx.default_device() == mx.gpu
        and mx.metal.is_nax_available()
    ):
        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet

        from .qwen4_decode_input import gdn_prefill_bank

        for obj in body.modules():
            if type(obj) is Qwen4ExpGatedDeltaNet and not obj.training:
                gdn_prefill_bank(obj)

    # The single-row kernels bind immutable operands at model setup. Keep
    # their switches and the MTP exclusion off the per-layer hot path.
    decode = not mtp
    decode_down = decode and envs.VLLM_METAL_QWEN4_HC_DECODE_DOWN
    decode_up = decode and envs.VLLM_METAL_QWEN4_HC_DECODE_UP_MIX
    decode_final = decode and envs.VLLM_METAL_QWEN4_HC_FINAL
    if (
        decode_down
        or decode_up
        or decode_final
        or envs.VLLM_METAL_QWEN4_HC_UP_MIX
        or envs.VLLM_METAL_QWEN4_COMPILED_HC
        or envs.VLLM_METAL_QWEN4_HC_DECODE_NORM
        or (mtp and envs.VLLM_METAL_QWEN4_VERIFY_HC_FUSED)
        or envs.VLLM_METAL_QWEN4_HC_HYBRID_PROJECTION
    ):
        # Include the final mixer, which has no injection projection.
        for hc in body.modules():
            if type(hc) is not Qwen4ExpGatedResidual:
                continue
            up = hc.input_mix_weight_up
            linear = up.inner if type(up) is _PackedProjection else up
            if (
                hc.hc_count == 4
                and hc.hidden_size == 2048
                and supports_hc_up_mix(linear)
            ):
                object.__setattr__(hc, "_up_mix_linear", linear)
                if decode_up and type(up) is _PackedProjection and up._verify_by_depth:
                    object.__setattr__(hc, "_decode_up", DecodeUp.bind(up, linear))
                object.__setattr__(
                    hc,
                    "_up_mix_operands",
                    (linear.weight, linear.scales, linear.biases),
                )
                down = hc.input_mix_weight_down
                if (
                    type(down) is _PrefillLinear
                    and down._verify_by_depth
                    and ("block_inject_weight" in hc or decode_final)
                ):
                    plan = prepare_hc_projection(down, hc.get("block_inject_weight"))
                    object.__setattr__(hc, "_hc_projection", plan)
                    if plan is not None:
                        hc._decode_down = (
                            decode_down if plan.inject is not None else decode_final
                        )
                hc.__class__ = FusedHCUpMix
