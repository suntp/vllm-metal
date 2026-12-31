# SPDX-License-Identifier: Apache-2.0
"""Linear attention (Gated DeltaNet) with paged Metal state dispatch.

Decomposes the mlx_lm GDN module's forward pass and routes eligible decode or
prefill-containing batches through lazy Metal GDN kernels.  Unsupported shapes
or disabled lazy paths use the eager conv / C++ Metal recurrent fallback path.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gated_delta import compute_g
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedDeltaNet,
    Qwen4ExpRMSNormGated,
)
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, Qwen4Decode, get_context
from vllm_metal.attention.impls.affine_q8_verify import affine_q8_verify
from vllm_metal.attention.impls.gdn_lazy import (
    GDNLazyKernels,
    GDNRecurrentDecodeRequest,
    GDNRecurrentPrefillRequest,
    qwen4_decode_gates,
)
from vllm_metal.attention.impls.gdn_spec import (
    GDNSpecVerifyStep,
    is_spec_verify_batch,
    stash_spec_verify_layer,
)
from vllm_metal.attention.impls.ple_batch import conv_tail_indices, gather_with_prefixes
from vllm_metal.attention.impls.qwen4_decode_input import (
    supports_decode_input,
    try_input_bank,
)
from vllm_metal.attention.impls.qwen4_gdn_step import qwen4_gdn_step
from vllm_metal.attention.impls.qwen4_verify import (
    MIN_MATRIX_ROWS,
    VerifyFusion,
    is_verify_window,
)
from vllm_metal.attention.impls.qwen4_verify_projection import (
    project_verify_decode_rows,
    tree_output_projection,
)
from vllm_metal.metal import get_ops

_DEFAULT_RECURRENT_DECODE_THREADGROUP_DV = 4
_EXPANDED_RECURRENT_DECODE_THREADGROUP_DV = 8


logger = init_logger(__name__)
_verify_gdn = VerifyFusion("GDN")
_verify_pair = VerifyFusion("GDN pair step")
_single_step = VerifyFusion("GDN single step")


def is_linear_attention(module: nn.Module) -> bool:
    """Return True for an mlx_lm GatedDeltaNet module (Qwen3.5 family, Qwen3-Next).

    Matches the projection layout the wrapper dispatches on, so Mamba-2 mixers
    (``in_proj`` + ``conv1d``) are not mistaken for GDN.
    """
    return hasattr(module, "conv1d") and (
        hasattr(module, "in_proj_qkv") or hasattr(module, "in_proj_qkvz")
    )


@dataclass(frozen=True)
class _GDNForwardState:
    x: mx.array
    cu_seqlens: list[int]
    num_requests: int
    total_tokens: int
    slot_ids: list[int]
    num_decode_requests: int
    is_spec_verify: bool = False
    exact_verify_projection: bool = False
    compact_decode: bool = False
    fused_verify: bool = False
    fused_step: bool = False
    varlen_prework: bool = False
    slim_qwen4: bool = False
    single_decode: bool = False
    decode_step: Qwen4Decode | None = None


@dataclass(frozen=True)
class _GDNLazyPolicy:
    """Named lazy-kernel policy derived from the GDN module layout.

    The lazy kernels are gated by structural capabilities rather than by model
    name.  Keeping those decisions in one object makes the supported layouts
    explicit:

    - combined QKVZ projection: Qwen3-Next style, cheapest handoff path
    - separate projection with expanded value state: Qwen3.6 style, use the
      conservative fp32/stable-pool handoff policy
    - separate projection with compact value state: Qwen3.5 style, avoid the
      extra conv-prefill launch but keep lazy recurrent prefill
    """

    combined_qkvz_projection: bool
    expanded_recurrent_value_state: bool

    @classmethod
    def from_module(cls, inner: nn.Module) -> _GDNLazyPolicy:
        return cls(
            combined_qkvz_projection=hasattr(inner, "in_proj_qkvz"),
            expanded_recurrent_value_state=inner.num_v_heads > inner.num_k_heads,
        )

    def should_try_conv_prefill_lazy(self) -> bool:
        return self.combined_qkvz_projection or self.expanded_recurrent_value_state

    def recurrent_decode_threadgroup_dv(self) -> int:
        if self.uses_conservative_recurrent_prefill_policy():
            return _EXPANDED_RECURRENT_DECODE_THREADGROUP_DV
        return _DEFAULT_RECURRENT_DECODE_THREADGROUP_DV

    def recurrent_prefill_compute_dtype(self) -> mx.Dtype | None:
        if self.uses_conservative_recurrent_prefill_policy():
            return mx.float32
        return None

    def should_defer_recurrent_prefill_state(self, num_requests: int) -> bool:
        return (
            num_requests > 1 and not self.uses_conservative_recurrent_prefill_policy()
        )

    def uses_conservative_recurrent_prefill_policy(self) -> bool:
        return not self.combined_qkvz_projection and self.expanded_recurrent_value_state


class GDNPagedAttentionWrapper(nn.Module):
    """Wraps a GDN linear attention module for paged state dispatch.

    The forward pass decomposes the mlx_lm GDN module into:
    1. Projections (in_proj_qkv, z, a, b) — stateless, batched
    2. Conv1d with request-local state prefixes
    3. Q/K/V split + RMS norm + gating — stateless, batched
    4. Recurrent update — lazy Metal decode/prefill fast paths, with fallback
    5. Output norm + projection — stateless, batched

    When no ``PagedAttentionContext`` is active, delegates to the original
    module unchanged.
    """

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_gdn_layer_idx", layer_idx)
        object.__setattr__(self, "_gdn_cache_idx", cache_idx)
        object.__setattr__(self, "_gdn_storage", state_cache)
        object.__setattr__(self, "_gdn_lazy", GDNLazyKernels.shared())
        object.__setattr__(self, "_gdn_lazy_policy", _GDNLazyPolicy.from_module(inner))

    @property
    def _gdn_state_cache(self) -> PagedStateCache:
        return self._gdn_storage.compact_input or self._gdn_storage

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        """Refresh pooled state refs in place (cached model reuse)."""
        object.__setattr__(self, "_gdn_cache_idx", cache_idx)
        object.__setattr__(self, "_gdn_storage", state_cache)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: nn.Module | None = None,
        position_ids: mx.array | None = None,
        **kwargs: Any,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            # GDN is recurrent — does not use position_ids; drop it.
            return self._inner(x, mask=mask, cache=cache)

        if ctx.draft_tree is not None:
            return ctx.draft_tree.gdn(self, x, ctx)
        state = self._prepare_gdn_forward_state(x, ctx)
        if state.is_spec_verify and not self._lazy_kernels_enabled():
            raise NotImplementedError(
                "Speculative decode verification on hybrid GDN models "
                "requires the lazy GDN kernels (VLLM_METAL_GDN_LAZY_KERNELS); "
                "the eager fallback updates state in place and cannot stage "
                "verify spans for rollback."
            )
        if state.fused_verify and state.total_tokens not in _verify_gdn.ready:
            return self._check_verify(
                state, _verify_gdn, replace(state, fused_verify=False, slim_qwen4=False)
            )
        if self._can_fuse_step(state):
            check = _verify_pair if state.is_spec_verify else _single_step
            fused = replace(state, fused_step=True)
            if state.total_tokens not in check.ready:
                return self._check_verify(fused, check, state)
            state = fused
        return self._forward_gdn(state)

    def _can_fuse_step(self, state: _GDNForwardState) -> bool:
        if state.is_spec_verify:
            if not (
                (state.fused_verify or state.varlen_prework)
                and state.num_decode_requests == state.num_requests
                and state.total_tokens == 2 * state.num_requests
                and state.x.dtype == mx.bfloat16
                and _verify_pair.ready.get(state.total_tokens) is not False
                and envs.VLLM_METAL_QWEN4_VERIFY_GDN_FUSED
                and all(i * 2 == offset for i, offset in enumerate(state.cu_seqlens))
            ):
                return False
        elif not (
            state.single_decode
            and state.compact_decode
            and _single_step.ready.get(1) is not False
            and self._use_decode_prework(state)
            and envs.VLLM_METAL_QWEN4_GDN_DECODE_GATES
        ):
            return False
        inner = self._inner
        return (
            inner.num_k_heads == 16
            and inner.num_v_heads == 32
            and inner.head_k_dim == inner.head_v_dim == 128
            and inner.conv_kernel_size == 4
            and type(inner.norm) is Qwen4ExpRMSNormGated
            and getattr(inner, "sharding_group", None) is None
        )

    def _use_decode_prework(self, state: _GDNForwardState) -> bool:
        # MTP also issues ordinary single rows without a decode snapshot.
        return self._lazy_kernels_enabled() and (
            state.decode_step.gdn_prework
            if state.decode_step
            else envs.VLLM_METAL_QWEN4_GDN_DECODE_PREWORK
        )

    def _check_verify(
        self, state: _GDNForwardState, check: VerifyFusion, reference: _GDNForwardState
    ) -> mx.array:
        # Both scans must start at depth zero. The reference owns the real
        # pending updates and stash, even if the candidate fails mid-launch.
        cache = self._gdn_state_cache
        idx = self._gdn_cache_idx
        cache.apply_pending_conv_state(idx)
        cache.apply_pending_recurrent_state(idx)
        scratch = PagedStateCache(
            ([cache.conv_states[idx]], [cache.recurrent_states[idx]])
        )
        probe = GDNPagedAttentionWrapper(self._inner, self._gdn_layer_idx, 0, scratch)

        def traced(wrapper, inputs):
            y = wrapper._forward_gdn(inputs)
            pool = wrapper._gdn_state_cache
            layer = wrapper._gdn_cache_idx
            result = (
                y,
                pool.pending_conv_states[layer],
                pool.pending_recurrent_states[layer],
            )
            if not inputs.is_spec_verify:
                return result
            stash = pool.spec_verify_stash.layers[-1]
            return (
                *result,
                stash.mixed_qkv,
                stash.q,
                stash.k,
                stash.v,
                stash.g,
                stash.beta,
            )

        return check.run(
            state.total_tokens,
            lambda: traced(probe, state),
            lambda: traced(self, reference),
        )[0]

    def _forward_gdn(self, state: _GDNForwardState) -> mx.array:
        if (
            not state.is_spec_verify
            and not state.num_decode_requests
            and type(self._inner) is Qwen4ExpGatedDeltaNet
            and (
                state.num_requests == 1
                or getattr(get_context(), "finishing_prefills", False)
            )
            and self._should_try_conv_prefill_containing_lazy(state)
        ):
            from .qwen4_gdn_prefill import try_wide_prefill

            output = try_wide_prefill(self, state)
            if output is not None:
                return output
        mixed_qkv, z, a, b = self._project_inputs(state)
        if state.fused_step:
            step = qwen4_gdn_step(
                self._inner,
                self._gdn_state_cache,
                self._gdn_cache_idx,
                state.slot_ids,
                mixed_qkv,
                z,
                a,
                b,
                single=not state.is_spec_verify,
                hidden=state.x
                if (ctx := get_context()) is not None
                and ctx.is_qwen4_verify_batch
                and ctx.qwen4_matrix_rows
                else None,
            )
            if step is not None:
                if state.is_spec_verify:
                    self._stash_spec_verify(state, mixed_qkv, *step[1:])
                return self._project(self._inner.out_proj, step[0], state)
            # A shadow run must not validate two copies of the fallback.
            check = _verify_pair if state.is_spec_verify else _single_step
            if state.total_tokens not in check.ready:
                raise RuntimeError("GDN step requires BF16 activations and FP32 state")
        fused_qkv = self._try_qwen4_packed_prework(mixed_qkv, state)
        if fused_qkv is None:
            conv_packed = self._run_conv(mixed_qkv, state)
            q, k, v = self._split_and_normalize(conv_packed, state)
        else:
            q, k, v = fused_qkv
        g, beta = self._compute_gates(a, b, state)
        y_flat = None
        if (ctx := get_context()) is not None and getattr(
            ctx, "prompt_checkpoints", None
        ):
            y_flat = self._save_prefill_state(ctx, state, mixed_qkv, (q, k, v, g, beta))
        if y_flat is None:
            y_flat = self._run_recurrent(q, k, v, g, beta, state)
        if state.is_spec_verify:
            self._stash_spec_verify(state, mixed_qkv, q, k, v, g, beta)
        return self._project_output(
            y_flat, z, state, fused_prework=fused_qkv is not None
        )

    def _save_prefill_state(self, ctx, state, raw, inputs):
        """Return the full scan when it also captured the prompt checkpoints."""
        cache = self._gdn_state_cache
        idx = self._gdn_cache_idx
        group = cache.layer_group_ordinal(idx)
        checkpoints = [
            (i, offset, targets[group]) for i, offset, targets in ctx.prompt_checkpoints
        ]
        destinations = [dst for _, _, dst in checkpoints]
        cache.require_allocated_slots(destinations)
        if len(set(destinations)) != len(destinations) or not set(
            destinations
        ).isdisjoint(state.slot_ids):
            raise RuntimeError(
                "GDN checkpoint aliases an active slot or another checkpoint"
            )
        if (
            state.varlen_prework
            and not state.is_spec_verify
            and self._lazy_kernels_enabled()
        ):
            result = self._try_prefill_scan(*inputs, state, checkpoints=checkpoints)
            if result is not None:
                ends = [state.cu_seqlens[i] + offset for i, offset, _ in checkpoints]
                rows = mx.concatenate([raw[:, end - 3 : end] for end in ends])
                cache.write_conv_rows(
                    idx,
                    mx.contiguous(rows),
                    mx.array(destinations, mx.int32),
                )
                return result
        # Other kernels still need a separate replay into the reserved slot.
        cache.apply_pending_recurrent_state(idx)
        for row, offset, dst in checkpoints:
            start = state.cu_seqlens[row]
            end = start + offset
            cache.copy_slots([state.slot_ids[row]], [dst], [idx])
            ids = mx.array([dst], mx.int32)
            cache.write_conv_rows(idx, mx.contiguous(raw[:, end - 3 : end]), ids)
            checkpoint = replace(
                state,
                x=state.x[:, start:end],
                cu_seqlens=[0, offset],
                num_requests=1,
                total_tokens=offset,
                slot_ids=[dst],
                num_decode_requests=0,
                is_spec_verify=False,
                compact_decode=False,
                fused_verify=False,
                slim_qwen4=False,
            )
            self._run_recurrent(*(a[:, start:end] for a in inputs), checkpoint)
        return None

    def _try_qwen4_packed_prework(
        self, mixed_qkv: mx.array, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array, mx.array] | None:
        # The original two-row prework also serves non-MTP verify batches.
        verify = state.fused_verify or (
            state.is_spec_verify
            and (
                state.varlen_prework
                or (
                    state.num_decode_requests == state.num_requests == 1
                    and state.total_tokens == 2
                )
            )
        )
        prefill = (
            not state.is_spec_verify
            and state.num_decode_requests < state.num_requests
            and (not state.num_decode_requests or state.varlen_prework)
        )
        # Pure one-token decode: the same launch replaces the conv kernel, the
        # Q/K split and both L2 norms, and its tail feeds the next decode.
        decode = (
            not state.is_spec_verify
            and state.num_decode_requests == state.num_requests == state.total_tokens
        )
        if decode:
            eligible = self._use_decode_prework(state)
        else:
            eligible = (verify or prefill) and (
                self._should_try_conv_prefill_containing_lazy(state)
            )
        if (
            not eligible
            or type(self._inner) is not Qwen4ExpGatedDeltaNet
            or type(self._inner.norm) is not Qwen4ExpRMSNormGated
            or mixed_qkv.dtype != state.x.dtype
        ):
            return None
        result = self._gdn_lazy.try_qwen4_prefill_prework(
            mixed_qkv,
            self._inner,
            self._gdn_state_cache,
            self._gdn_cache_idx,
            state.slot_ids,
            state.cu_seqlens,
            compact_decode=state.compact_decode or state.fused_verify,
            slim_verify=state.slim_qwen4,
            fast_host=state.decode_step is not None,
        )

        if verify and result is not None:
            logger.info_once("Qwen4 fused GDN verification active")
        if decode and result is not None:
            logger.info_once("Qwen4 fused GDN decode prework active")
        return result

    def _stash_spec_verify(
        self,
        state: _GDNForwardState,
        mixed_qkv: mx.array,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
    ) -> None:
        """Stage this layer's verify activations for the acceptance fixup."""
        state_cache = self._gdn_state_cache
        stash = state_cache.spec_verify_stash
        if stash is None:
            stash = GDNSpecVerifyStep(slim_qwen4=state.slim_qwen4)
            state_cache.spec_verify_stash = stash
        stash_spec_verify_layer(
            stash,
            cache_idx=self._gdn_cache_idx,
            slot_ids=state.slot_ids,
            cu_seqlens=state.cu_seqlens,
            num_decode_requests=state.num_decode_requests,
            compute_dtype=self._recurrent_prefill_compute_dtype(),
            decode_threadgroup_dv=self._recurrent_decode_threadgroup_dv(),
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            mixed_qkv=mixed_qkv,
        )

    def _can_fuse_verify(self, ctx: PagedAttentionContext, x: mx.array) -> bool:
        inner = self._inner
        policy = ctx.qwen4_verify_policy
        if policy is not None:
            if not policy.fuse_gdn or not policy.matches(x, 2048):
                return False
        elif not (
            is_verify_window(ctx, x)
            and envs.VLLM_METAL_QWEN4_VERIFY_GDN_FUSED
            and x.shape[-1] == 2048
        ):
            return False
        return (
            _verify_gdn.ready.get(x.shape[1]) is not False
            and type(inner) is Qwen4ExpGatedDeltaNet
            and not inner.training
            and type(norm := inner["norm"]) is Qwen4ExpRMSNormGated
            and norm.activation == "sigmoid"
            and (inner.num_k_heads, inner.num_v_heads) == (16, 32)
            and inner.head_k_dim == inner.head_v_dim == 128
            and inner.conv_kernel_size == 4
            and self._gdn_state_cache.dtype
            == inner["conv1d"]["weight"].dtype
            == norm["weight"].dtype
            == x.dtype
        )

    def _prepare_gdn_forward_state(
        self, x: mx.array, ctx: PagedAttentionContext
    ) -> _GDNForwardState:
        cu_seqlens = ctx.cu_seqlens
        if cu_seqlens is None or len(cu_seqlens) < 2:
            raise RuntimeError("GDN wrapper requires cu_seqlens in context")

        num_requests = len(cu_seqlens) - 1
        slot_ids = self._gdn_state_cache.step_slot_ids(
            ctx, self._gdn_cache_idx, num_requests
        )

        step = ctx.qwen4_decode
        verify = ctx.qwen4_verify_policy is not None or (
            step is None and is_spec_verify_batch(ctx.num_decode_requests, cu_seqlens)
        )
        fused_verify = verify and self._can_fuse_verify(ctx, x)
        inner = self._inner
        varlen = (
            num_requests > 1
            and type(inner) is Qwen4ExpGatedDeltaNet
            and envs.VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK
            and not inner.training
            and type(inner.conv1d) is nn.Conv1d
            and (
                inner.conv1d.stride,
                inner.conv1d.dilation,
                inner.conv1d.padding,
                inner.conv1d.groups,
            )
            == (1, 1, 0, inner.conv_dim)
            and ctx.segment_positions is None
            and not ctx.qwen4_final_tail_rows
            and x.ndim == 3
            and x.shape[0] == 1
            and x.shape[-1] == inner.hidden_size
            and x.dtype in (mx.bfloat16, mx.float16)
            and mx.default_device() == mx.gpu
            and cu_seqlens[0] == 0
            and cu_seqlens[-1] == x.shape[1]
            and all(lo < hi for lo, hi in pairwise(cu_seqlens))
        )
        single = (
            not verify
            and type(inner) is Qwen4ExpGatedDeltaNet
            and x.shape[:2] == (1, 1)
            and ctx.is_single_text_decode
        )
        return _GDNForwardState(
            x=x,
            cu_seqlens=cu_seqlens,
            num_requests=num_requests,
            total_tokens=x.shape[1],
            slot_ids=slot_ids,
            num_decode_requests=ctx.num_decode_requests,
            exact_verify_projection=(
                verify and isinstance(self._inner, Qwen4ExpGatedDeltaNet)
            ),
            is_spec_verify=verify,
            fused_verify=fused_verify,
            slim_qwen4=fused_verify and ctx.qwen4_verify_graph is not None,
            varlen_prework=varlen,
            decode_step=step,
            compact_decode=(
                single
                and x.dtype in (mx.bfloat16, mx.float16)
                and (
                    step.gdn_compact
                    if step
                    else envs.VLLM_METAL_QWEN4_GDN_DECODE_COMPACT
                )
            ),
            single_decode=single and supports_decode_input(inner, x),
        )

    def _project_inputs(
        self, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        # === Step 1: Projections (stateless, on full packed input) ===
        inner = self._inner
        total_tokens = state.total_tokens
        x = state.x

        if state.single_decode or state.slim_qwen4:
            projected = try_input_bank(inner, x)
            if projected is not None:
                return projected

        if (
            "in_proj_qkvz" in inner
            if state.decode_step
            else hasattr(inner, "in_proj_qkvz")
        ):
            # Qwen3-Next style: combined projections
            q_pre, k_pre, v_pre, z, b, a = inner.fix_query_key_value_ordering(
                inner.in_proj_qkvz(x), inner.in_proj_ba(x)
            )
            # z: [1, total_tokens, num_v_heads, head_v_dim]
            # b, a: [1, total_tokens, num_v_heads]
            mixed_qkv = mx.concatenate(
                [
                    q_pre.reshape(1, total_tokens, -1),
                    k_pre.reshape(1, total_tokens, -1),
                    v_pre.reshape(1, total_tokens, -1),
                ],
                axis=-1,
            )
        else:
            # Qwen3.5 style: separate projections
            mixed_qkv = self._project(
                inner.in_proj_qkv, x, state
            )  # [1, total_tokens, conv_dim]
            z = self._project(inner.in_proj_z, x, state)  # [1, total_tokens, Hv * Dv]
            # Submit both independent GDN projections before constructing
            # gates, recurrent state updates and the rest of the backbone.
            if (
                not state.num_decode_requests
                and not state.is_spec_verify
                and type(inner) is Qwen4ExpGatedDeltaNet
                and not inner.training
                and envs.VLLM_METAL_QWEN4_STAGED_SUBMIT
            ):
                mx.async_eval(mixed_qkv, z)
                logger.info_once("Qwen4 GDN prefill projection staging active")
            if not state.slim_qwen4:
                z = z.reshape(1, total_tokens, -1, inner.head_v_dim)
            if state.fused_verify:
                # mlx-vlm's gate projections use a singleton gather-QMM with
                # all-zero indices. Retain its per-row qmv_fast reduction.
                b = affine_q8_verify(inner.in_proj_b, x)
                a = affine_q8_verify(inner.in_proj_a, x)
                if a is not None and b is not None:
                    return mixed_qkv, z, a, b
            project_gates = getattr(inner, "_project_gates", None)
            b, a = (
                project_gates(x)
                if project_gates is not None
                else (inner.in_proj_b(x), inner.in_proj_a(x))
            )

        return mixed_qkv, z, a, b

    @staticmethod
    def _project(linear, x, state):
        if not state.exact_verify_projection:
            return linear(x)
        # Retain the original three-row route outside the compact MTP path.
        if state.fused_verify or (
            state.num_decode_requests == 1 and state.cu_seqlens == [0, 3]
        ):
            from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection

            projected = affine_q8_verify(_unwrap_projection(linear), x)
            if projected is not None:
                return projected
        if state.num_decode_requests > 1 and state.total_tokens >= MIN_MATRIX_ROWS:
            from vllm_metal.attention.impls.qwen4_prefill import _unwrap_projection
            from vllm_metal.attention.impls.qwen4_verify_projection import (
                packed_projection,
            )

            candidate = packed_projection(_unwrap_projection(linear), x)
            if candidate is not None:
                return candidate
        # Run one time position per request, preserving native decode's
        # projection layout. A flat [1, requests * depth, hidden] is not the
        # same kernel shape, even when both kernels perform the same matmul.
        merged = project_verify_decode_rows(
            linear, x, state.cu_seqlens, state.num_decode_requests
        )
        decode_rows = state.cu_seqlens[state.num_decode_requests]
        if decode_rows == x.shape[1]:
            return merged
        return mx.concatenate((merged, linear(x[:, decode_rows:])), axis=1)

    def _run_conv(self, mixed_qkv: mx.array, state: _GDNForwardState) -> mx.array:
        # === Step 2: Conv1d with stable state slots ===
        inner = self._inner
        state_cache = self._gdn_state_cache
        cache_idx = self._gdn_cache_idx
        slot_ids = state.slot_ids

        if state.num_decode_requests == state.num_requests and not state.is_spec_verify:
            conv_packed = self._gdn_lazy.try_conv_decode(
                mixed_qkv, inner, state_cache, cache_idx, slot_ids
            )
            if conv_packed is not None:
                return conv_packed
        elif self._should_try_conv_prefill_containing_lazy(state):
            conv_packed = self._gdn_lazy.try_conv_prefill(
                mixed_qkv, inner, state_cache, cache_idx, slot_ids, state.cu_seqlens
            )
            if conv_packed is not None:
                return conv_packed

        state_cache.apply_pending_conv_state(cache_idx)
        defer_conv_state = self._should_defer_conv_prefill_containing_state(state)
        if state.varlen_prework:
            packed = self._try_varlen_conv(mixed_qkv, state, defer_conv_state)
            if packed is not None:
                return packed
        conv_outputs = []
        conv_updates = []
        for req_idx in range(state.num_requests):
            slot = slot_ids[req_idx]
            start = state.cu_seqlens[req_idx]
            end = state.cu_seqlens[req_idx + 1]
            req_qkv = mixed_qkv[:, start:end, :]

            # Load conv state from stable slot.
            conv_state = state_cache.conv_states[cache_idx][slot : slot + 1]
            conv_input = mx.concatenate([conv_state, req_qkv], axis=1)

            # Prefill-containing batches keep compact updates so model_runner
            # avoids submitting the full max_num_seqs conv pool.
            new_conv = conv_input[:, -(inner.conv_kernel_size - 1) :]
            if defer_conv_state:
                conv_updates.append(new_conv)
            else:
                state_cache.write_conv_rows(
                    cache_idx, new_conv, mx.array([slot], dtype=mx.int32)
                )

            conv_out = nn.silu(inner.conv1d(conv_input))
            # Take only the output tokens (not the conv state prefix)
            conv_outputs.append(conv_out[:, -(end - start) :, :])

        if defer_conv_state:
            state_cache.set_pending_conv_state(
                cache_idx,
                slot_ids,
                mx.concatenate(conv_updates, axis=0).astype(state_cache.dtype),
            )

        return mx.concatenate(conv_outputs, axis=1)

    def _try_varlen_conv(
        self, mixed_qkv: mx.array, state: _GDNForwardState, defer: bool
    ) -> mx.array | None:
        conv = self._inner.conv1d
        width = self._inner.conv_kernel_size - 1
        cache, index = self._gdn_state_cache, self._gdn_cache_idx
        dim = self._inner.conv_dim
        if not (
            width > 0
            and conv.weight.shape == (dim, width + 1, 1)
            and mixed_qkv.shape == (1, state.total_tokens, dim)
            and mixed_qkv.dtype == state.x.dtype == cache.dtype == conv.weight.dtype
            and cache.conv_states[index].shape[1:] == (width, dim)
        ):
            return None
        slots = mx.array(state.slot_ids, dtype=mx.int32)
        history = cache.gather_conv_rows(index, slots)
        packed, positions = gather_with_prefixes(
            mixed_qkv, history, state.cu_seqlens, xp=mx
        )
        # Discard the convolution windows straddling two requests.
        output = mx.take(nn.silu(conv(packed)), positions - width, axis=1)
        ends = mx.array(conv_tail_indices(state.cu_seqlens, width))
        tails = mx.take(packed, ends, axis=1).reshape(history.shape)
        if defer:
            cache.set_pending_conv_state(index, state.slot_ids, tails)
        else:
            cache.write_conv_rows(index, tails, slots)
        return output

    def _split_and_normalize(
        self, conv_packed: mx.array, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array, mx.array]:
        # === Step 3: Split Q/K/V + norm ===
        inner = self._inner
        q, k, v = [
            t.reshape(1, state.total_tokens, h, d)
            for t, h, d in zip(
                mx.split(
                    conv_packed,
                    [inner.key_dim, 2 * inner.key_dim],
                    axis=-1,
                ),
                [inner.num_k_heads, inner.num_k_heads, inner.num_v_heads],
                [inner.head_k_dim, inner.head_k_dim, inner.head_v_dim],
                strict=True,
            )
        ]
        normalize_qk = getattr(inner, "_normalize_qk", None)
        if normalize_qk is not None:
            q, k = normalize_qk(q, k)
        else:
            inv_scale = k.shape[-1] ** -0.5
            rms_eps = 1e-6 * inv_scale**2
            q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
            k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
        return q, k, v

    def _compute_gates(
        self, a: mx.array, b: mx.array, state: _GDNForwardState
    ) -> tuple[mx.array, mx.array]:
        # === Step 4: Gating (stateless) ===
        # compute_g returns FP32. Keep it: a near-one decay rounds to 1 in half
        # precision, even when the recurrent cache is half. The lazy kernels
        # read g as float; only the single-dtype fallback casts it.
        # beta keeps the activation dtype.
        if state.decode_step:
            a_log, dt_bias = self._inner["A_log"], self._inner["dt_bias"]
        else:
            a_log, dt_bias = self._inner.A_log, self._inner.dt_bias
        if state.single_decode and envs.VLLM_METAL_QWEN4_GDN_DECODE_GATES:
            gates = qwen4_decode_gates(a_log, a, dt_bias, b)
            if gates is not None:
                return gates
        g = compute_g(a_log, a, dt_bias)
        beta = mx.sigmoid(b)
        if beta.dtype != state.x.dtype:
            beta = beta.astype(state.x.dtype)
        return g, beta

    def _try_prefill_scan(self, q, k, v, g, beta, state, *, checkpoints=()):
        request = GDNRecurrentPrefillRequest(
            checkpoints=checkpoints,
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            state_cache=self._gdn_state_cache,
            cache_idx=self._gdn_cache_idx,
            slot_ids=state.slot_ids,
            output_dtype=state.x.dtype,
            cu_seqlens=state.cu_seqlens,
            compute_dtype=self._recurrent_prefill_compute_dtype(),
            defer_state_scatter=self._should_defer_recurrent_prefill_state(state),
            compact_verify=state.fused_verify,
            verify_bf16=state.varlen_prework
            and state.is_spec_verify
            and state.num_decode_requests == state.num_requests,
            slim_verify=state.slim_qwen4,
            qwen4_prefill=(
                type(self._inner) is Qwen4ExpGatedDeltaNet and not state.is_spec_verify
            ),
            num_decode_requests=state.num_decode_requests,
        )
        return self._gdn_lazy.try_recurrent_prefill(request)

    def _run_recurrent(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: _GDNForwardState,
    ) -> mx.array:
        # === Step 5: Batched recurrent update ===
        if state.num_decode_requests == state.num_requests and not state.is_spec_verify:
            request = GDNRecurrentDecodeRequest(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                state_cache=self._gdn_state_cache,
                cache_idx=self._gdn_cache_idx,
                slot_ids=state.slot_ids,
                output_dtype=state.x.dtype,
                threadgroup_dv=self._recurrent_decode_threadgroup_dv(),
                compact_decode=state.compact_decode,
            )
            y_flat = self._gdn_lazy.try_recurrent_decode(request)
            if y_flat is not None:
                return y_flat
        elif self._should_try_recurrent_prefill_containing_lazy(state):
            y_flat = self._try_prefill_scan(q, k, v, g, beta, state)
            if y_flat is not None:
                return y_flat
            if state.is_spec_verify:
                raise RuntimeError(
                    "speculative verify span was ineligible for the GDN state "
                    "scan kernel; hybrid speculative decode cannot fall back "
                    "to in-place state updates (staging would be lost)"
                )
        self._gdn_state_cache.apply_pending_recurrent_state(self._gdn_cache_idx)
        return self._run_recurrent_fallback(q, k, v, g, beta, state)

    def _should_try_recurrent_prefill_containing_lazy(
        self, state: _GDNForwardState
    ) -> bool:
        return (
            self._lazy_kernels_enabled()
            and (state.num_decode_requests < state.num_requests or state.is_spec_verify)
            and state.total_tokens > state.num_requests
        )

    def _lazy_kernels_enabled(self) -> bool:
        return self._gdn_lazy.enabled

    def _should_defer_conv_prefill_containing_state(
        self, state: _GDNForwardState
    ) -> bool:
        return self._lazy_kernels_enabled() and (
            state.num_decode_requests < state.num_requests or state.is_spec_verify
        )

    def _should_try_conv_prefill_containing_lazy(self, state: _GDNForwardState) -> bool:
        # The prefill conv kernel removes per-request Python dispatch, but
        # compact separate-projection variants are small enough that the extra
        # Metal launch can dominate long prompts.  Keep those on the existing
        # eager conv path while enabling the lazy conv path for combined-QKVZ
        # and expanded-value-state variants where measured handoff cost is
        # larger.
        return (
            self._lazy_kernels_enabled()
            and (state.num_decode_requests < state.num_requests or state.is_spec_verify)
            and self._gdn_lazy_policy.should_try_conv_prefill_lazy()
        )

    def _recurrent_decode_threadgroup_dv(self) -> int:
        # Expanded separate-projection variants have more value-state work per
        # decode step and benefit from grouping more Dv rows per threadgroup.
        # Compact separate-projection and combined-QKVZ variants stay on the
        # original launch shape, which benchmarks better for those layouts.
        return self._gdn_lazy_policy.recurrent_decode_threadgroup_dv()

    def _recurrent_prefill_compute_dtype(self) -> mx.Dtype | None:
        return self._gdn_lazy_policy.recurrent_prefill_compute_dtype()

    def _should_defer_recurrent_prefill_state(self, state: _GDNForwardState) -> bool:
        # Verify spans always defer: the pre-forward state in the stable pool
        # is the depth-0 rollback point the acceptance fixup re-scans from.
        return self._lazy_kernels_enabled() and (
            state.is_spec_verify
            or self._gdn_lazy_policy.should_defer_recurrent_prefill_state(
                state.num_requests
            )
        )

    def _run_recurrent_fallback(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: _GDNForwardState,
    ) -> mx.array:
        # C++ Metal fallback path.
        self._gdn_state_cache.apply_pending_recurrent_state(self._gdn_cache_idx)
        inner = self._inner
        total_tokens = state.total_tokens
        n_hk = inner.num_k_heads
        n_hv = inner.num_v_heads
        d_k = inner.head_k_dim
        d_v = inner.head_v_dim

        # Flatten for kernel: remove batch dim.
        # The native kernel uses one buffer dtype and accumulates in float32.
        # Promote only as needed to preserve input, state, and output precision.
        recurrent_pool = self._gdn_state_cache.recurrent_states[self._gdn_cache_idx]
        # g is FP32 from _compute_gates; exclude it so it does not promote the
        # single-dtype native buffers. It is cast with the other inputs below.
        kernel_dtype = mx.result_type(q, k, v, beta, recurrent_pool, state.x)
        if recurrent_pool.dtype != kernel_dtype:
            raise RuntimeError(
                f"GDN fallback does not support {recurrent_pool.dtype} recurrent "
                f"state with {kernel_dtype} kernel buffers. Set "
                f"--mamba-ssm-cache-dtype {str(kernel_dtype).removeprefix('mlx.core.')} "
                "to enable in-place state updates."
            )
        q_flat = mx.contiguous(q.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype))
        k_flat = mx.contiguous(k.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype))
        v_flat = mx.contiguous(v.reshape(total_tokens, n_hv, d_v).astype(kernel_dtype))
        g_flat = mx.contiguous(g.reshape(total_tokens, n_hv).astype(kernel_dtype))
        beta_flat = mx.contiguous(beta.reshape(total_tokens, n_hv).astype(kernel_dtype))

        cu_seqlens_arr = mx.array(state.cu_seqlens, dtype=mx.int32)
        # Stable request → slot mapping from model_runner's allocator.
        slot_mapping = mx.array(state.slot_ids, dtype=mx.int32)

        ops = get_ops()
        y_flat, recurrent_pool = ops.gdn_linear_attention(
            q_flat,
            k_flat,
            v_flat,
            g_flat,
            beta_flat,
            recurrent_pool,
            cu_seqlens_arr,
            slot_mapping,
            n_hk,
            n_hv,
            d_k,
            d_v,
        )
        # Publish the primitive's state output to the shared storage owner;
        # subsequent aliases and output consumers inherit its dependencies.
        self._gdn_state_cache.store_recurrent_state(self._gdn_cache_idx, recurrent_pool)
        return y_flat.astype(state.x.dtype)

    def _project_output(
        self,
        y_flat: mx.array,
        z: mx.array,
        state: _GDNForwardState,
        *,
        fused_prework: bool = False,
    ) -> mx.array:
        # === Step 6: Output norm + projection ===
        inner = self._inner
        # Both slim verification and the decode input bank return flat Z.
        # Metal consumes it directly. MLX's grouped norm needs both inputs in 4D.
        flat_z = z.ndim == 3
        out = y_flat
        if not (flat_z and fused_prework):
            out = y_flat.reshape(
                1, state.total_tokens, inner.num_v_heads, inner.head_v_dim
            )
            if flat_z:
                z = z.reshape(out.shape)
        if fused_prework:
            out = self._gdn_lazy.qwen4_prefill_norm_gate(
                out,
                z,
                inner.norm,
                compact_decode=state.compact_decode or state.fused_verify,
            )
        else:
            out = inner.norm(out, z).reshape(1, state.total_tokens, -1)
        projected = (
            tree_output_projection(inner.out_proj, out) if fused_prework else None
        )
        out = (
            self._project(inner.out_proj, out, state)
            if projected is None
            else projected
        )
        # mlx-lm shards out_proj in place; its __call__ owns the reduction
        # that the paged path bypasses (unlike SDPA's ShardedToAllLinear).
        group = getattr(inner, "sharding_group", None)
        if group is not None:
            out = mx.distributed.all_sum(out, group=group)
        return out
