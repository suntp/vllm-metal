# SPDX-License-Identifier: Apache-2.0
"""Lazy Gated DeltaNet kernels for MLX/Metal execution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from threading import Lock
from typing import Any, ClassVar

import mlx.core as mx
from mlx_lm.models.gated_delta import compute_g

import vllm_metal.envs as envs
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import CacheViews
from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source, get_ops

_RECURRENT_PREFILL_INPUTS = [
    "q",
    "k",
    "v",
    "g",
    "beta",
    "state_in",
    "cu_seqlens",
    "slot_mapping",
    "num_requests",
]
_GDN_CONV1D_V2_SOURCE = _read_v2_metal_source("gdn_conv1d_silu_decode.metal")
_GDN_CONV1D_PREFILL_V2_SOURCE = _read_v2_metal_source("gdn_conv1d_silu_prefill.metal")
_GDN_RECURRENT_DECODE_V2_SOURCE = _read_v2_metal_source("gdn_recurrent_decode.metal")
_GDN_RECURRENT_PREFILL_V2_SOURCE = _read_v2_metal_source("gdn_recurrent_prefill.metal")
_QWEN4_PREFILL_HEAD_DIM = 128
_RECURRENT_SIMDGROUP_WIDTH = 32
_RECURRENT_MAX_KEY_HEAD_DIM = 256
_RECURRENT_PREFILL_THREADGROUP_DV = 4
_RECURRENT_PREFILL_PACKED_THREADGROUP_DV = 2
# The packed prefill kernel gives each lane Dk/4 state elements and packs
# 32/4 value rows per SIMD-group, so it needs Dk == 128 and Dv % 8 == 0.
_RECURRENT_PREFILL_PACKED_KEY_HEAD_DIM = 128
_RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP = 8


@cache
def _single_decode_indices(tokens: int) -> tuple[mx.array, mx.array]:
    # The selected state row is always at slot zero, even for a nonzero page.
    return mx.array([0, tokens], dtype=mx.int32), mx.array([0], dtype=mx.int32)


@cache
def _norm_eps(eps: float) -> mx.array:
    return mx.array(eps, dtype=mx.float32)


@cache
def _decode_gate_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_decode_gates",
        input_names=["a_log", "a", "dt_bias", "b"],
        output_names=["g", "beta"],
        source=_read_v2_metal_source("qwen4_gdn_decode_gates.metal"),
        header=_read_v2_metal_source("qwen4_gdn_gates.metal"),
        compile_options={"math_mode": "safe"},
    )


@cache
def _gate_check(log_dtype: mx.Dtype, bias_dtype: mx.Dtype) -> VerifyFusion:
    return VerifyFusion(f"GDN gates ({log_dtype}, {bias_dtype})")


def qwen4_decode_gates(
    a_log: mx.array, a: mx.array, dt_bias: mx.array, b: mx.array
) -> tuple[mx.array, mx.array] | None:
    """Compute decay and beta for one BF16 row without broadcasting the weights."""
    if not (
        a.shape == b.shape == (1, 1, 32)
        and a.dtype == b.dtype == mx.bfloat16
        and a_log.shape == dt_bias.shape == (32,)
        and a_log.dtype in (mx.bfloat16, mx.float32)
        and dt_bias.dtype in (mx.bfloat16, mx.float32)
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return None
    check = _gate_check(a_log.dtype, dt_bias.dtype)

    def fused():
        g, beta = _decode_gate_kernel()(
            inputs=[a_log, a, dt_bias, b],
            template=[("S", dt_bias.dtype)],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[a.shape, b.shape],
            output_dtypes=[mx.float32, mx.bfloat16],
        )
        return g, beta

    return check.run(1, fused, lambda: (compute_g(a_log, a, dt_bias), mx.sigmoid(b)))


def _prework_weight(inner, conv_dim, dtype, fast_host):
    if fast_host:
        cached = inner.__dict__.get("_decode_prework")
        if (
            cached is not None
            and cached[0] == conv_dim
            and cached[1].dtype == dtype
            and cached[2].matches(inner)
        ):
            return cached[1]
        inner.__dict__.pop("_decode_prework", None)
    conv, norm = inner.conv1d, inner.norm
    weight = conv.weight
    if not (
        dtype == weight.dtype == norm.weight.dtype
        and norm.activation == "sigmoid"
        and norm.weight.shape == (_QWEN4_PREFILL_HEAD_DIM,)
        and weight.shape == (conv_dim, 4, 1)
        and getattr(conv, "bias", None) is None
    ):
        return None
    if fast_host:
        bindings = get_ops().ModuleBindings(inner, [conv, norm])
        object.__setattr__(inner, "_decode_prework", (conv_dim, weight, bindings))
    return weight


def _single_decode_state(
    cache: PagedStateCache, index: int, slots: list[int], *, conv: bool
) -> mx.array:
    """Consume a matching compact update or drain it before switching slots."""
    (slot,) = slots
    if conv:
        pending = cache.pending_conv_state(index, slots)
        if pending is not None and pending.dtype == cache.dtype:
            return pending
        cache.apply_pending_conv_state(index)
        pool = cache.conv_states[index]
    else:
        pending = cache.pending_recurrent_state(index, slots)
        if pending is not None:
            return pending
        cache.apply_pending_recurrent_state(index)
        pool = cache.recurrent_states[index]
    return pool[slot : slot + 1]


@dataclass(frozen=True)
class GDNRecurrentRequest:
    """Common inputs for one lazy GDN recurrent kernel attempt."""

    q: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    state_cache: PagedStateCache
    cache_idx: int
    slot_ids: list[int]
    output_dtype: mx.Dtype

    @property
    def total_tokens(self) -> int:
        return self.q.shape[1]

    @property
    def num_key_heads(self) -> int:
        return self.q.shape[2]

    @property
    def num_value_heads(self) -> int:
        return self.v.shape[2]

    @property
    def key_head_dim(self) -> int:
        return self.q.shape[3]

    @property
    def value_head_dim(self) -> int:
        return self.v.shape[3]


@dataclass(frozen=True)
class GDNRecurrentDecodeRequest(GDNRecurrentRequest):
    """Inputs for one lazy GDN recurrent decode attempt."""

    threadgroup_dv: int = 4
    compact_decode: bool = False


@dataclass(frozen=True)
class GDNRecurrentPrefillRequest(GDNRecurrentRequest):
    """Inputs for one lazy GDN recurrent prefill-containing attempt."""

    cu_seqlens: list[int]
    compute_dtype: mx.Dtype | None = None
    defer_state_scatter: bool = False
    qwen4_prefill: bool = False
    num_decode_requests: int = 0
    compact_verify: bool = False
    slim_verify: bool = False
    verify_bf16: bool = False
    # Batch row, request-local boundary and destination slot.
    checkpoints: Sequence[tuple[int, int, int]] = ()


class GDNLazyKernels:
    """Owner for lazy GDN fast-path policy and kernels.

    The fast path uses ``mx.fast.metal_kernel`` source snippets from
    ``kernels_v2``.  Unlike the legacy recurrent C++ path, these kernels
    materialize compact conv/recurrent state updates.  Conv decode scatters
    updates back into the stable cache pool; recurrent decode and eligible
    prefill defer compact updates until the next slot-order change, fallback,
    materialize, or release boundary.  Callers fall back to the legacy path
    when a request shape is ineligible.
    """

    _shared: ClassVar[GDNLazyKernels | None] = None
    _shared_enabled: ClassVar[bool | None] = None
    _shared_lock: ClassVar[Lock] = Lock()

    def __init__(
        self,
        *,
        enabled: bool,
        conv_kernel: Any | None = None,
        conv_prefill_kernel: Any | None = None,
        recurrent_decode_kernel: Any | None = None,
        recurrent_prefill_kernel: Any | None = None,
    ) -> None:
        self._enabled = enabled
        if not enabled:
            self._conv_kernel = None
            self._conv_prefill_kernel = None
            self._recurrent_decode_kernel = None
            self._recurrent_prefill_kernel = None
            return

        self._conv_kernel = (
            conv_kernel
            if conv_kernel is not None
            else self._make_kernel(
                "gdn_conv1d_silu_decode_v2",
                ["input", "conv_state_in", "weights", "slot_mapping", "num_requests"],
                ["output", "conv_state_out"],
                _GDN_CONV1D_V2_SOURCE,
            )
        )
        self._conv_prefill_kernel = (
            conv_prefill_kernel
            if conv_prefill_kernel is not None
            else self._make_kernel(
                "gdn_conv1d_silu_prefill_v2",
                [
                    "input",
                    "conv_state_in",
                    "weights",
                    "cu_seqlens",
                    "slot_mapping",
                    "num_requests",
                    "total_tokens",
                ],
                ["output", "conv_state_out"],
                _GDN_CONV1D_PREFILL_V2_SOURCE,
            )
        )
        self._recurrent_decode_kernel = (
            recurrent_decode_kernel
            if recurrent_decode_kernel is not None
            else self._make_kernel(
                "gdn_recurrent_decode_v2",
                [
                    "q",
                    "k",
                    "v",
                    "g",
                    "beta",
                    "state_in",
                    "slot_mapping",
                    "num_requests",
                ],
                ["y", "state_out"],
                _GDN_RECURRENT_DECODE_V2_SOURCE,
            )
        )
        self._recurrent_prefill_kernel = (
            recurrent_prefill_kernel
            if recurrent_prefill_kernel is not None
            else self._make_kernel(
                "gdn_recurrent_prefill_v2",
                _RECURRENT_PREFILL_INPUTS,
                ["y", "state_out"],
                _GDN_RECURRENT_PREFILL_V2_SOURCE,
            )
        )

    @classmethod
    def from_env(cls) -> GDNLazyKernels:
        return cls(enabled=envs.VLLM_METAL_GDN_LAZY_KERNELS)

    @property
    def enabled(self) -> bool:
        """Return whether lazy GDN kernels are enabled for this owner."""
        return self._enabled

    @classmethod
    def shared(cls) -> GDNLazyKernels:
        """Get the process-level lazy GDN kernel owner.

        The env kill switch is read when the shared owner is acquired;
        existing wrappers keep the owner they stored at construction time.
        """
        with cls._shared_lock:
            enabled = envs.VLLM_METAL_GDN_LAZY_KERNELS
            if cls._shared is None or cls._shared_enabled != enabled:
                cls._shared = cls(enabled=enabled)
                cls._shared_enabled = enabled
            return cls._shared

    @classmethod
    def reset_shared_for_tests(cls) -> None:
        """Reset the shared lazy GDN kernel owner for tests."""
        with cls._shared_lock:
            cls._shared = None
            cls._shared_enabled = None

    @staticmethod
    def _make_kernel(
        name: str,
        input_names: list[str],
        output_names: list[str],
        source: str,
        *,
        header: str = "",
    ) -> Any | None:
        if not mx.metal.is_available():
            return None

        @cache
        def build(compact: bool):
            return mx.fast.metal_kernel(
                name=name,
                input_names=input_names,
                output_names=output_names,
                source=source,
                header=header,
                ensure_row_contiguous=compact,
            )

        kernel = build(False)

        def run(*, inputs, compact_decode=False, **kwargs):
            if compact_decode:
                # Only one state slab is bound. MLX checks the actual strides
                # at dispatch without a Contiguous primitive for each input.
                return build(True)(inputs=inputs, **kwargs)
            inputs = [
                mx.contiguous(value)
                if isinstance(value, mx.array)
                and key not in ("state_in", "conv_state_in")
                else value
                for key, value in zip(input_names, inputs, strict=True)
            ]
            return kernel(inputs=inputs, **kwargs)

        return run

    def try_conv_decode(
        self,
        mixed_qkv: mx.array,
        inner: Any,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: list[int],
    ) -> mx.array | None:
        """Run the lazy GDN conv decode fast path, or return None."""
        num_requests = len(slot_ids)
        total_tokens = mixed_qkv.shape[1]
        if not (
            self._enabled
            and self._conv_kernel is not None
            and total_tokens == num_requests
        ):
            return None

        conv_dim = state_cache.conv_dim
        kernel_size = inner.conv_kernel_size
        state_view = state_cache.conv_state_for_decode(cache_idx, slot_ids)
        conv_state_in = state_view.state
        weight = inner.conv1d.weight
        output_dtype = mx.result_type(mixed_qkv, conv_state_in, weight)

        mixed_qkv_2d = mixed_qkv.reshape(num_requests, conv_dim)
        slot_ids_arr = state_view.cache_slot_ids
        state_slot_ids_arr = state_view.state_slot_ids

        grid_size = num_requests * conv_dim
        tg_size = min(256, grid_size)
        state_updates_shape = (num_requests, kernel_size - 1, conv_dim)

        kernel_inputs = [
            mixed_qkv_2d,
            conv_state_in,
            weight,
            state_slot_ids_arr,
            num_requests,
        ]
        template = [
            ("T", output_dtype),
            ("StT", conv_state_in.dtype),
            ("CONV_DIM", conv_dim),
            ("KERNEL_SIZE", kernel_size),
        ]
        conv_silu_out, conv_state_updates = self._conv_kernel(
            inputs=kernel_inputs,
            template=template,
            grid=(grid_size, 1, 1),
            threadgroup=(tg_size, 1, 1),
            output_shapes=[(num_requests, conv_dim), state_updates_shape],
            output_dtypes=[output_dtype, conv_state_in.dtype],
        )
        state_cache.write_conv_rows(cache_idx, conv_state_updates, slot_ids_arr)
        if state_view.uses_compact_state:
            state_cache.clear_pending_conv_state(cache_idx)
        return conv_silu_out.reshape(1, total_tokens, conv_dim)

    def try_conv_prefill(
        self,
        mixed_qkv: mx.array,
        inner: Any,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: list[int],
        cu_seqlens: list[int],
    ) -> mx.array | None:
        """Run the lazy GDN conv prefill-containing fast path, or return None."""
        num_requests = len(slot_ids)
        total_tokens = mixed_qkv.shape[1]
        prefill_batch = (
            total_tokens > num_requests
            and len(cu_seqlens) == num_requests + 1
            and cu_seqlens[0] == 0
            and cu_seqlens[-1] == total_tokens
            and all(cu_seqlens[i + 1] > cu_seqlens[i] for i in range(num_requests))
        )
        if not (
            self._enabled and self._conv_prefill_kernel is not None and prefill_batch
        ):
            return None

        conv_dim = state_cache.conv_dim
        kernel_size = inner.conv_kernel_size
        state_len = kernel_size - 1
        if state_cache.has_pending_conv_state(cache_idx):
            state_cache.apply_pending_conv_state(cache_idx)
        conv_state_in = state_cache.conv_states[cache_idx]
        output_dtype = mx.result_type(mixed_qkv, conv_state_in, inner.conv1d.weight)
        mixed_qkv_2d = mixed_qkv.reshape(total_tokens, conv_dim)
        slot_ids_arr = mx.array(slot_ids, dtype=mx.int32)
        cu_seqlens_arr = mx.array(cu_seqlens, dtype=mx.int32)

        state_updates_shape = (num_requests, state_len, conv_dim)
        grid_size = (total_tokens + num_requests * state_len) * conv_dim
        tg_size = min(256, grid_size)
        conv_out, conv_state_updates = self._conv_prefill_kernel(
            inputs=[
                mixed_qkv_2d,
                conv_state_in,
                inner.conv1d.weight,
                cu_seqlens_arr,
                slot_ids_arr,
                num_requests,
                total_tokens,
            ],
            template=[
                ("T", output_dtype),
                ("StT", conv_state_in.dtype),
                ("CONV_DIM", conv_dim),
                ("KERNEL_SIZE", kernel_size),
            ],
            grid=(grid_size, 1, 1),
            threadgroup=(tg_size, 1, 1),
            output_shapes=[(total_tokens, conv_dim), state_updates_shape],
            output_dtypes=[output_dtype, conv_state_in.dtype],
        )
        state_cache.set_pending_conv_state(cache_idx, slot_ids, conv_state_updates)
        return conv_out.reshape(1, total_tokens, conv_dim)

    @classmethod
    @cache
    def _qwen4_prefill_kernels(cls) -> tuple[Any, Any]:
        prework = cls._make_kernel(
            "qwen4_gdn_prefill_conv_l2",
            [
                "input",
                "conv_state_in",
                "weights",
                "cu_seqlens",
                "slot_mapping",
                "num_requests",
            ],
            ["q_out", "k_out", "v_out", "conv_state_out"],
            _read_v2_metal_source("qwen4_gdn_prefill_conv_l2.metal"),
            header=_read_v2_metal_source("qwen4_gdn_common.metal"),
        )
        norm_gate = cls._make_kernel(
            "qwen4_gdn_prefill_norm_gate",
            ["y", "z", "weight", "eps"],
            ["out"],
            _read_v2_metal_source("qwen4_gdn_prefill_norm_gate.metal"),
            header=_read_v2_metal_source("qwen4_gdn_common.metal"),
        )
        return prework, norm_gate

    def try_qwen4_prefill_prework(
        self,
        mixed_qkv: mx.array,
        inner: Any,
        state_cache: PagedStateCache,
        cache_idx: int,
        slot_ids: list[int],
        cu_seqlens: list[int],
        *,
        compact_decode: bool = False,
        slim_verify: bool = False,
        fast_host: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array] | None:
        """Fuse Qwen4's four-tap causal convolution, SiLU, and Q/K L2 norm."""
        dtype = mixed_qkv.dtype
        heads_k = inner.num_k_heads
        heads_v = inner.num_v_heads
        head_dim = _QWEN4_PREFILL_HEAD_DIM
        heads = 2 * heads_k + heads_v
        conv_dim = heads * head_dim
        total_tokens = mixed_qkv.shape[1]
        if not (
            self._enabled
            and dtype in (mx.bfloat16, mx.float16)
            and dtype == state_cache.dtype
            and inner.head_k_dim == inner.head_v_dim == head_dim
            and inner.conv_kernel_size == 4
            and mixed_qkv.shape == (1, total_tokens, conv_dim)
        ):
            return None
        weight = _prework_weight(inner, conv_dim, dtype, fast_host)
        if weight is None:
            return None
        pool = state_cache.conv_states
        direct = slim_verify and isinstance(pool, CacheViews)
        shape = (
            pool.shape(cache_idx)
            if isinstance(pool, CacheViews)
            else pool[cache_idx].shape
        )
        if shape[1:] != (3, conv_dim):
            return None
        kernel, norm_gate = self._qwen4_prefill_kernels()
        if kernel is None or norm_gate is None:
            return None

        if compact_decode:
            if total_tokens > 1:
                # Even a matching pending tail is the rollback point. Publish
                # it before binding a compact view of the stable pool.
                state_cache.apply_pending_conv_state(cache_idx)
            if direct:
                (slot,) = slot_ids
                conv_state = pool.block_range(cache_idx, slot, slot + 1)
            else:
                conv_state = _single_decode_state(
                    state_cache, cache_idx, slot_ids, conv=True
                )
            cu, slots = _single_decode_indices(total_tokens)
        else:
            state_cache.apply_pending_conv_state(cache_idx)
            conv_state = state_cache.conv_states[cache_idx]
            cu = mx.array(cu_seqlens, dtype=mx.int32)
            slots = mx.array(slot_ids, dtype=mx.int32)
        q, k, v, conv_updates = kernel(
            inputs=[mixed_qkv, conv_state, weight, cu, slots, len(slot_ids)],
            compact_decode=compact_decode,
            template=[("T", dtype), ("HK", heads_k), ("HV", heads_v)],
            grid=(32 * heads, total_tokens, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (1, total_tokens, heads_k, head_dim),
                (1, total_tokens, heads_k, head_dim),
                (1, total_tokens, heads_v, head_dim),
                (len(slot_ids), 3, conv_dim),
            ],
            output_dtypes=[dtype] * 4,
        )
        if compact_decode:
            # The kernel already consumed the old tail. Do not scatter it.
            state_cache.clear_pending_conv_state(cache_idx)
        state_cache.set_pending_conv_state(cache_idx, slot_ids, conv_updates)
        return q, k, v

    def qwen4_prefill_norm_gate(
        self, y: mx.array, z: mx.array, norm: Any, *, compact_decode: bool = False
    ) -> mx.array:
        """Apply Qwen4 RMSNorm and its FP32 sigmoid gate in one launch."""
        _, kernel = self._qwen4_prefill_kernels()
        tokens, heads, dim = y.shape[-3:]
        eps = (
            _norm_eps(norm.eps)
            if compact_decode
            else mx.array(norm.eps, dtype=mx.float32)
        )
        (out,) = kernel(
            inputs=[y, z, norm.weight, eps],
            compact_decode=compact_decode,
            template=[("T", y.dtype), ("HV", heads)],
            grid=(32 * heads, tokens, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, tokens, heads * dim)],
            output_dtypes=[y.dtype],
        )
        return out

    def try_recurrent_decode(
        self,
        request: GDNRecurrentDecodeRequest,
    ) -> mx.array | None:
        """Run the lazy GDN recurrent decode fast path, or return None."""
        total_tokens = request.total_tokens
        n_hk = request.num_key_heads
        n_hv = request.num_value_heads
        d_k = request.key_head_dim
        d_v = request.value_head_dim
        num_requests = len(request.slot_ids)
        # The Metal source uses one SIMD group across Dk and a
        # fixed-size per-thread register array, matching the original C++
        # kernel's practical key-head-dim envelope. Fall back for unusual head
        # dimensions rather than silently dropping remainder channels.
        recurrent_shape_supported = (
            d_k % _RECURRENT_SIMDGROUP_WIDTH == 0 and d_k <= _RECURRENT_MAX_KEY_HEAD_DIM
        )
        if not (
            self._enabled
            and self._recurrent_decode_kernel is not None
            and total_tokens == num_requests
            and recurrent_shape_supported
        ):
            return None

        state_cache = request.state_cache
        if request.compact_decode:
            state_in = _single_decode_state(
                state_cache, request.cache_idx, request.slot_ids, conv=False
            )
            _, state_slot_ids_arr = _single_decode_indices(1)
            # Flat Metal indexing ignores the leading singleton batch axis.
            activations = [request.q, request.k, request.v, request.g, request.beta]
        else:
            state_view = state_cache.recurrent_state_for_decode(
                request.cache_idx, request.slot_ids
            )
            state_in = state_view.state
            state_slot_ids_arr = state_view.state_slot_ids
            activations = [
                request.q.reshape(total_tokens, n_hk, d_k),
                request.k.reshape(total_tokens, n_hk, d_k),
                request.v.reshape(total_tokens, n_hv, d_v),
                request.g.reshape(total_tokens, n_hv),
                request.beta.reshape(total_tokens, n_hv),
            ]
        template = [
            ("T", request.output_dtype),
            ("StT", state_in.dtype),
            ("Dk", d_k),
            ("Dv", d_v),
            ("Hk", n_hk),
            ("Hv", n_hv),
        ]
        y_out, state_updates = self._recurrent_decode_kernel(
            inputs=[*activations, state_in, state_slot_ids_arr, num_requests],
            compact_decode=request.compact_decode,
            template=template,
            grid=(_RECURRENT_SIMDGROUP_WIDTH, d_v, num_requests * n_hv),
            threadgroup=(_RECURRENT_SIMDGROUP_WIDTH, request.threadgroup_dv, 1),
            output_shapes=[(total_tokens, n_hv, d_v), (num_requests, n_hv, d_v, d_k)],
            output_dtypes=[request.output_dtype, state_in.dtype],
        )
        # Park the compact update instead of scattering it into the stable
        # pool.  A steady-state decode chain then reads and writes only
        # ``num_requests`` slabs per step; without this each step also copies
        # the update into the pool, doubling recurrent state traffic.
        #
        # State selection above already drained any pending
        # update whose slot order did not match, so the only pending state
        # that can still be live here is this layer's own previous step —
        # which ``state_updates`` supersedes.  Clear it rather than letting
        # ``set_pending_recurrent_state`` scatter that stale slab first.
        state_cache.clear_pending_recurrent_state(request.cache_idx)
        state_cache.set_pending_recurrent_state(
            request.cache_idx, request.slot_ids, state_updates
        )
        return y_out

    @classmethod
    @cache
    def _qwen4_pipelined_kernel(cls) -> Any | None:
        return cls._make_kernel(
            "qwen4_gdn_pipelined_prefill",
            _RECURRENT_PREFILL_INPUTS,
            ["y", "state_out"],
            _read_v2_metal_source("qwen4_gdn_pipelined.metal"),
        )

    def try_recurrent_prefill(
        self,
        request: GDNRecurrentPrefillRequest,
    ) -> mx.array | None:
        """Run the lazy GDN recurrent prefill-containing fast path, or return None."""
        total_tokens = request.total_tokens
        n_hk = request.num_key_heads
        n_hv = request.num_value_heads
        d_k = request.key_head_dim
        d_v = request.value_head_dim
        num_requests = len(request.slot_ids)
        recurrent_shape_supported = (
            d_k % _RECURRENT_SIMDGROUP_WIDTH == 0 and d_k <= _RECURRENT_MAX_KEY_HEAD_DIM
        )
        prefill_batch = (
            total_tokens > num_requests
            and len(request.cu_seqlens) == num_requests + 1
            and request.cu_seqlens[0] == 0
            and request.cu_seqlens[-1] == total_tokens
            and all(
                request.cu_seqlens[i + 1] - request.cu_seqlens[i] >= 1
                for i in range(num_requests)
            )
        )
        if not (
            self._enabled
            and self._recurrent_prefill_kernel is not None
            and prefill_batch
            and recurrent_shape_supported
        ):
            return None

        state_cache = request.state_cache
        if state_cache.has_pending_recurrent_state(request.cache_idx):
            state_cache.apply_pending_recurrent_state(request.cache_idx)
        pool = state_cache.recurrent_states
        direct = request.slim_verify and isinstance(pool, CacheViews)
        kernel_dtype = request.compute_dtype or request.output_dtype
        if direct:
            state_dtype = pool.descriptors[request.cache_idx][-1]
        else:
            state_in = pool[request.cache_idx]
            state_dtype = state_in.dtype
        bf16_scan = (
            (request.compact_verify or request.qwen4_prefill or request.verify_bf16)
            and (n_hk, n_hv, d_k, d_v) == (16, 32, 128, 128)
            and state_dtype == kernel_dtype == request.g.dtype == mx.float32
            and request.q.dtype == request.k.dtype == request.v.dtype
            and request.v.dtype
            == request.beta.dtype
            == request.output_dtype
            == mx.bfloat16
        )
        compact = (
            request.compact_verify
            and bf16_scan
            and num_requests == request.num_decode_requests == 1
            and total_tokens in (2, 3)
            and request.defer_state_scatter
        )
        if compact:
            # The scan widens each load to FP32, including beta. Keep the
            # exact same packed reduction and round only its output to BF16.
            (slot,) = request.slot_ids
            state_in = (
                pool.block_range(request.cache_idx, slot, slot + 1)
                if direct
                else state_in[slot : slot + 1]
            )
            cu_seqlens_arr, slot_ids_arr = _single_decode_indices(total_tokens)
            kernel_dtype = request.output_dtype
        else:
            if direct:
                state_in = pool[request.cache_idx]
            cu = request.cu_seqlens
            slots = request.slot_ids
            if request.checkpoints:
                # Point each row to its ordered (stop, output) pairs.
                # Slots remain in caller order for the scatter below.
                meta = [[] for _ in range(num_requests)]
                slots = slots.copy()
                for row, stop, dst in request.checkpoints:
                    if not 0 <= row < num_requests:
                        raise ValueError("Invalid GDN checkpoint row")
                    if not 0 < stop < cu[row + 1] - cu[row] or (
                        meta[row] and stop <= meta[row][-2]
                    ):
                        raise ValueError("Invalid GDN checkpoint offset")
                    meta[row].extend((stop, len(slots)))
                    slots.append(dst)
                cu = cu + [0] * num_requests
                for row, pairs in enumerate(meta):
                    cu[num_requests + 1 + row] = len(cu)
                    cu.extend(pairs)
                    cu.append(0)
            slot_ids_arr = mx.array(slots, dtype=mx.int32)
            cu_seqlens_arr = mx.array(cu, dtype=mx.int32)

        pipeline = None
        if (
            request.qwen4_prefill
            and request.num_decode_requests < num_requests
            and bf16_scan
            and not envs.VLLM_METAL_DISABLE_NAX
        ):
            # Each grid plane reads its own span and mapped source slot.
            # Writes stay in batch order for the existing state scatter.
            pipeline = self._qwen4_pipelined_kernel()
            if pipeline is not None:
                kernel_dtype = request.output_dtype

        if request.checkpoints and pipeline is None:
            return None

        if request.verify_bf16 and bf16_scan:
            kernel_dtype = request.output_dtype
        if compact or (request.verify_bf16 and bf16_scan):
            activations = [request.q, request.k, request.v, request.g, request.beta]
        else:
            activations = [
                request.q.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype),
                request.k.reshape(total_tokens, n_hk, d_k).astype(kernel_dtype),
                request.v.reshape(total_tokens, n_hv, d_v).astype(kernel_dtype),
                request.g.reshape(total_tokens, n_hv),
                request.beta.reshape(total_tokens, n_hv).astype(kernel_dtype),
            ]
        use_packed_prefill = (
            d_k == _RECURRENT_PREFILL_PACKED_KEY_HEAD_DIM
            and d_v % _RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP == 0
        )
        template = [
            ("T", kernel_dtype),
            ("StT", state_dtype),
            ("Dk", d_k),
            ("Dv", d_v),
            ("Hk", n_hk),
            ("Hv", n_hv),
            ("Packed", use_packed_prefill),
        ]
        kernel = self._recurrent_prefill_kernel
        if pipeline is not None:
            kernel = pipeline
            template.append(("Checkpoint", bool(request.checkpoints)))
            grid = (128 * (d_v // 16), n_hv, num_requests)
            threadgroup = (128, 1, 1)
        elif use_packed_prefill:
            grid = (
                _RECURRENT_SIMDGROUP_WIDTH,
                d_v // _RECURRENT_PREFILL_PACKED_ROWS_PER_SIMDGROUP,
                num_requests * n_hv,
            )
            threadgroup = (
                _RECURRENT_SIMDGROUP_WIDTH,
                _RECURRENT_PREFILL_PACKED_THREADGROUP_DV,
                1,
            )
        else:
            grid = (_RECURRENT_SIMDGROUP_WIDTH, d_v, num_requests * n_hv)
            threadgroup = (
                _RECURRENT_SIMDGROUP_WIDTH,
                _RECURRENT_PREFILL_THREADGROUP_DV,
                1,
            )
        y_out, state_updates = kernel(
            inputs=[*activations, state_in, cu_seqlens_arr, slot_ids_arr, num_requests],
            compact_decode=compact,
            template=template,
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[
                (total_tokens, n_hv, d_v),
                (num_requests + len(request.checkpoints), n_hv, d_v, d_k),
            ],
            output_dtypes=[kernel_dtype, state_dtype],
        )
        if request.defer_state_scatter:
            if request.checkpoints:
                request.state_cache.write_recurrent_rows(
                    request.cache_idx,
                    state_updates[num_requests:],
                    slot_ids_arr[num_requests:],
                )
                state_updates = state_updates[:num_requests]
            request.state_cache.set_pending_recurrent_state(
                request.cache_idx, request.slot_ids, state_updates
            )
        else:
            request.state_cache.write_recurrent_rows(
                request.cache_idx, state_updates, slot_ids_arr
            )
        return y_out if compact else y_out.astype(request.output_dtype)
