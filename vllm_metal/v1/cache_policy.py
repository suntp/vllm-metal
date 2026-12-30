# SPDX-License-Identifier: Apache-2.0
"""Cache-policy ownership for the v1 Metal runtime."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import torch
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)

import vllm_metal.envs as envs
from vllm_metal.attention.caches.turboquant import (
    BLOCK_SIZE as TQ_BLOCK_SIZE,
)
from vllm_metal.attention.caches.turboquant import (
    QUANT_PARAMS,
    V_QUANT_PARAMS,
    packed_dim,
    prefill_workspace_bytes,
)
from vllm_metal.attention.impls.turboquant_prefill import (
    dtype_head_reason,
    workspace_upper_bound,
)
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.attention.runtime.hybrid_plan import HybridRuntimePlan, StateCachePlan
from vllm_metal.attention.runtime.mla import MLAPagedAttentionRuntime
from vllm_metal.attention.runtime.protocol import PagedAttentionRuntime
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.attention.yoco import try_enable_gemma4_yoco_fast_prefill
from vllm_metal.config import (
    MetalConfig,
    get_config,
)
from vllm_metal.stt.policy import STT_SCHED_AVAILABLE_BYTES
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE
from vllm_metal.utils import CommitProbe, probe_commit
from vllm_metal.v1.gemma4_mtp import Gemma4MTPTargetMetadata
from vllm_metal.v1.kv_offload.config import (
    AUTO_POOL_KEY,
    aligned_chunk_bytes,
    hybrid_pool_bytes,
    request_chunk_count,
    uses_staging,
)
from vllm_metal.v1.model_adapter import ModelAdapter
from vllm_metal.v1.qwen_mtp_proposer import QwenMTPProposer

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_metal.v1.model_runner import MetalModelRunner
    from vllm_metal.v1.worker import MetalWorker

logger = init_logger(__name__)


@dataclass(frozen=True, kw_only=True)
class TurboQuantAttentionSpec(FullAttentionSpec):
    """FullAttentionSpec for TurboQuant-compressed KV cache.

    Publishes the packed per-(head, token) byte count through the base
    spec's ``state_content_bytes`` field so vLLM's scheduler budgets
    blocks from the true compressed page size — without lying about
    ``head_size``. Since vLLM 0.28.0 the scheduler derives ``page_size_bytes``
    from that field and ``real_page_size_bytes`` is only an alias, so
    overriding the latter would not reach it; publishing the field is the
    same mechanism upstream's ``TurboQuantAttentionBackend.customize_spec``
    uses for its packed layout.
    """

    k_quant: str
    v_quant: str

    def __post_init__(self) -> None:
        # Derive the packed per-cell size here, not in the builder, so a
        # bare construction can never fall back to the dense int8 formula
        # (the same in-class derivation pattern as the base head_size_v).
        super().__post_init__()
        if self.state_content_bytes is None:
            object.__setattr__(
                self,
                "state_content_bytes",
                turboquant_state_content_bytes(
                    self.head_size, self.k_quant, self.v_quant
                ),
            )

    @classmethod
    def merge(cls, specs: Sequence[FullAttentionSpec]) -> TurboQuantAttentionSpec:
        # vLLM's uniformity probe treats AssertionError as "mixed spec type".
        turbo_specs: list[TurboQuantAttentionSpec] = []
        for spec in specs:
            if not isinstance(spec, TurboQuantAttentionSpec):
                raise AssertionError(
                    "All attention layers in the same KV cache group must be "
                    "TurboQuantAttentionSpec."
                )
            turbo_specs.append(spec)
        if not turbo_specs:
            raise ValueError("TurboQuantAttentionSpec.merge() requires specs")

        k_set = {s.k_quant for s in turbo_specs}
        v_set = {s.v_quant for s in turbo_specs}
        if len(k_set) != 1 or len(v_set) != 1:
            raise ValueError(
                "All TurboQuant layers in the same cache group must share the "
                "same (k_quant, v_quant); mixed-quant groups are not supported."
            )
        first = turbo_specs[0]
        return cls(
            block_size=first.block_size,
            num_kv_heads=first.num_kv_heads,
            head_size=first.head_size,
            head_size_v=first.head_size_v,
            dtype=first.dtype,
            page_size_padded=first.page_size_padded,
            sliding_window=cls.merge_window_sizes(
                {s.sliding_window for s in turbo_specs if s.sliding_window is not None}
            ),
            attention_chunk_size=cls.merge_window_sizes(
                {
                    s.attention_chunk_size
                    for s in turbo_specs
                    if s.attention_chunk_size is not None
                }
            ),
            k_quant=k_set.pop(),
            v_quant=v_set.pop(),
        )


def turboquant_state_content_bytes(head_dim: int, k_quant: str, v_quant: str) -> int:
    """Packed bytes for one (head, token) cell: K + V payload plus scales.

    The scale term is 3 fp16 tensors (k_scale, v_scale, v_bias) per
    ``TQ_BLOCK_SIZE``-wide group, hence ``3 * scale_groups * 2`` bytes.
    """
    k_bits = QUANT_PARAMS[k_quant]["bits"]
    v_bits = V_QUANT_PARAMS[v_quant]["bits"]
    k_packed = packed_dim(head_dim, k_bits)
    v_packed = packed_dim(head_dim, v_bits)
    scale_groups = head_dim // TQ_BLOCK_SIZE
    return k_packed + v_packed + 3 * scale_groups * 2


def turboquant_page_size_bytes(
    block_size: int, num_kv_heads: int, head_dim: int, k_quant: str, v_quant: str
) -> int:
    """Calculate TurboQuant-compressed page size for one layer."""
    return (
        block_size
        * num_kv_heads
        * turboquant_state_content_bytes(head_dim, k_quant, v_quant)
    )


def _build_turboquant_attention_spec(
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    k_quant: str,
    v_quant: str,
) -> TurboQuantAttentionSpec:
    """Build a TurboQuantAttentionSpec for a single attention layer.

    The spec derives its packed ``state_content_bytes`` itself, so the
    scheduler allocates the right number of blocks and ``head_size``
    stays equal to the model's real head_dim.
    """
    return TurboQuantAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=torch.int8,
        k_quant=k_quant,
        v_quant=v_quant,
    )


# RAM caches and pools without a fixed request length retain the #1037 cap.
_AUTO_POOL_MAX_SHARE = 0.25


def _offload_blocks_per_chunk(extra: dict, block_size: int | None) -> int:
    if extra.get("block_size") and block_size:
        return max(1, int(extra["block_size"]) // block_size)
    return max(1, int(extra.get("blocks_per_chunk") or 1))


@dataclass(frozen=True)
class _AutoPoolLimits:
    target: int
    minimum: int
    request: int = 0
    staging_chunk_bytes: int = 0

    def size(self, kv_budget: int) -> int:
        target = max(self.target, self.minimum)
        if self.staging_chunk_bytes:
            return min(target, round_up(kv_budget, self.staging_chunk_bytes))
        cap = min(kv_budget - self.request, int(kv_budget * _AUTO_POOL_MAX_SHARE))
        return min(target, max(cap, self.minimum))


def _no_room_message(kv_budget: int, request: int, min_pool: int) -> str:
    needs = f"the smallest host pool ({min_pool / 2**20:.1f} MiB)"
    if request:
        needs = f"one --max-model-len request ({request / 2**20:.1f} MiB) and {needs}"
    return (
        f"KV offloading on Metal: the KV budget ({kv_budget / 2**20:.1f} MiB) "
        f"cannot hold {needs}. Raise --gpu-memory-utilization"
        + (" or lower --max-model-len." if request else ".")
    )


def _paging_message(room: int, request: int, min_pool: int) -> str:
    """Startup error when a paging machine has no room for one request and
    one host chunk. Never advises --kv-offloading-size, which the user did
    not set."""
    left = (
        "KV offloading on Metal: the machine is paging, and the memory left "
        f"for KV cache and host pool ({room / 2**20:.1f} MiB) cannot hold one "
        f"--max-model-len request ({request / 2**20:.1f} MiB)"
    )
    if request > room:
        # Not even one request fits, with or without offloading.
        return f"{left}. Free memory on the machine or lower --max-model-len."
    return (
        f"{left} and the smallest host pool ({min_pool / 2**20:.1f} MiB). Free "
        "memory on the machine, lower --max-model-len, or start without KV "
        "offloading."
    )


def uses_metal_offloading(vllm_config: VllmConfig) -> bool:
    """True when the Metal offloading connector is configured.

    The platform hook sets it. Other connectors keep upstream behaviour.
    """
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    return (
        getattr(kv_transfer_config, "kv_connector", None) == "MetalOffloadingConnector"
    )


@dataclass(frozen=True)
class _PagedAttentionPlan:
    fraction: float
    metal_limit: int
    usable_metal: int
    model_memory: int
    overhead: int
    per_block_bytes: int
    kv_budget: int
    # The staging limit is reported even when it reserves no resident memory.
    kv_offload_pool: int = 0
    kv_offload_pool_auto: bool = False
    kv_offload_pool_transient: bool = False
    sized_down_by_probe: bool = False
    explicit_kv_budget: int | None = None

    @property
    def user_sized_pool(self) -> bool:
        """True when the user sized the pool, so it is theirs to lower.

        An automatic pool was sized for the user, who never set the flag.
        """
        return bool(self.kv_offload_pool) and not self.kv_offload_pool_auto

    def format_breakdown(self) -> str:
        if self.explicit_kv_budget is not None:
            return (
                f"kv_cache_memory_bytes={self.explicit_kv_budget} "
                f"({self.explicit_kv_budget / 1e9:.2f}GB), "
                f"model_memory={self.model_memory / 1e9:.2f}GB, "
                f"overhead={self.overhead / 1e9:.2f}GB, "
                f"kv_offload_pool={self.kv_offload_pool / 1e9:.2f}GB, "
                f"kv_budget={self.kv_budget / 1e9:.2f}GB"
            )
        parts = [
            f"metal_limit={self.metal_limit / 1e9:.2f}GB",
            f"fraction={self.fraction}",
            f"usable_metal={self.usable_metal / 1e9:.2f}GB",
            f"model_memory={self.model_memory / 1e9:.2f}GB",
            f"overhead={self.overhead / 1e9:.2f}GB",
        ]
        if self.kv_offload_pool:
            suffix = " (transient)" if self.kv_offload_pool_transient else ""
            parts.append(f"kv_offload_pool={self.kv_offload_pool / 1e9:.2f}GB{suffix}")
        parts.append(f"kv_budget={self.kv_budget / 1e9:.2f}GB")
        return ", ".join(parts)

    def format_mitigations(self) -> str:
        if self.explicit_kv_budget is not None:
            return (
                "Increase --kv-cache-memory-bytes or unset it to use automatic "
                "sizing; --gpu-memory-utilization does not change an explicit budget."
            )
        if self.sized_down_by_probe:
            mitigations = [
                "close other applications to free memory (the startup probe "
                "saw this machine page memory out, so raising "
                "--gpu-memory-utilization will not help)",
                "use a smaller or more quantized model",
            ]
        else:
            mitigations = [
                f"increase --gpu-memory-utilization (currently {self.fraction})",
                "use a smaller or more quantized model",
            ]
        if self.user_sized_pool:
            mitigations.insert(0, "lower --kv-offloading-size")
        return "Mitigations: " + "; ".join(mitigations) + "."


# The commit probe (``vllm_metal.utils.probe_commit``) touches a bounded sample
# of the pool: enough to make the machine fault pages in and to notice it paging
# out to swap, small enough that the pages it forces resident (and then drops)
# never amount to the full multi-GB pool.
KV_COMMIT_SAMPLE_BYTES = 512 << 20

# Free memory the pool has to leave for everything else on the machine. Scaled
# off Metal's recommended working set, with a floor so a small machine keeps a
# small margin.
KV_COMMIT_RESERVE_FLOOR_BYTES = 1 << 30

# Memory the kernel may compress or swap out before the probe calls it
# pressure. A touch can stir a few MB of background paging out of other
# processes; a real shortfall moves a noticeable part of the sample. The floor
# keeps a small probe (where the fraction rounds to nothing) from treating that
# noise as pressure.
KV_COMMIT_SWAP_TOLERANCE_DIVISOR = 8
KV_COMMIT_SWAP_TOLERANCE_FLOOR_BYTES = 1 << 20


def _system_reserve(metal_limit: int) -> int:
    return max(KV_COMMIT_RESERVE_FLOOR_BYTES, metal_limit // 16)


def _ple_working_set_limit(
    physical: int, metal_limit: int, model_and_workspace: int, mapped: int
) -> int:
    """Combined KV room after allowing mapped rows to remain file-backed."""
    return max(
        0, physical - _system_reserve(metal_limit) - model_and_workspace - mapped
    )


def kv_swap_tolerance_bytes(probed_bytes: int) -> int:
    """Swap a probe of ``probed_bytes`` tolerates before it means pressure."""
    return max(
        KV_COMMIT_SWAP_TOLERANCE_FLOOR_BYTES,
        probed_bytes // KV_COMMIT_SWAP_TOLERANCE_DIVISOR,
    )


def kv_pool_bytes_after_probe(
    plan_bytes: int,
    probe: CommitProbe,
    *,
    reserve_bytes: int,
    future_reserved_bytes: int,
    swap_tolerance_bytes: int,
) -> int:
    """Pool bytes to allocate after a commit probe.

    The probe answers two different questions and only one of them is a reason
    to give capacity back. If the kernel had to move memory out of the way, into
    the compressor or out to swap, to fault the sample in, the machine has no
    headroom *now*: a pool it cannot back is served from swap, so size it to
    what is free, less ``reserve_bytes`` and less ``future_reserved_bytes``.

    ``future_reserved_bytes`` is memory the engine will allocate later out of
    the same free pool -- the TurboQuant prefill workspace, reserved offload
    pools -- so it is *not* reflected in ``probe.available_before`` yet and
    subtracting it is not double counting. Memory already allocated (the
    weights, the profiling buffers) is inside that measurement already and must
    not be subtracted again.

    If the probe merely ran on a machine with less free memory than the plan
    asks for, the planner reports this and keeps the requested capacity.
    """
    if probe.displaced_bytes <= swap_tolerance_bytes:
        return plan_bytes
    cap = probe.available_before - reserve_bytes - future_reserved_bytes
    return min(plan_bytes, max(0, cap))


class ModelCachePolicy:
    """Cache shape, size, and backend-selection policy for one runner."""

    def __init__(self, runner: MetalModelRunner, model_adapter: ModelAdapter) -> None:
        self._runner = runner
        self._model_adapter = model_adapter

    @cached_property
    def tq_prefill_workspace_bytes(self) -> int:
        """Resolve one reservation before KV sizing and reuse it during serving."""
        config = get_config()
        if not self._use_turboquant(config):
            return 0
        runner = self._runner
        cap = None
        # Speculation expands segments/lookahead beyond the ordinary scheduler
        # bounds. Preserve its allowance until those bounds are accounted for.
        # vLLM resolves max_model_len before workers start. Its later auto-fit
        # may shorten the context, but does not reclaim this fixed reservation.
        if runner.vllm_config.speculative_config is None:
            if reason := dtype_head_reason(
                self._require_kv_cache_dtype(), runner.head_dim
            ):
                cap = 0
                logger.info_once(
                    "Metal: TurboQuant prefill stays compressed (%s).", reason
                )
            else:
                cap = workspace_upper_bound(
                    max_model_len=runner.model_config.max_model_len,
                    max_num_seqs=runner.scheduler_config.max_num_seqs,
                    max_num_batched_tokens=runner.scheduler_config.max_num_batched_tokens,
                    num_query_heads=runner.model_config.get_num_attention_heads(
                        runner.vllm_config.parallel_config
                    ),
                    num_kv_heads=runner.num_kv_heads,
                    head_dim=runner.head_dim,
                    block_size=runner.cache_config.block_size,
                    key_quant_type=config.k_quant,
                    value_bits=V_QUANT_PARAMS[config.v_quant]["bits"],
                )
        return prefill_workspace_bytes(max_bytes=cap)

    def validate_paged_attention_support(self) -> None:
        """Validate that the loaded model can run on the paged-attention path."""
        self._require_supported_per_layer_shapes()
        # ``require_uniform_kv_heads`` is the fail-fast for configs whose
        # ``num_global_key_value_heads`` differs from ``num_key_value_heads``
        # and which would silently fall back to the scalar uniform cache
        # path with wrong sizing.  Adapters that populate
        # ``kv_heads_per_layer`` via ``build_per_layer_kv_shapes`` (Gemma4
        # 26B/31B) have already opted into the heterogeneous cache and
        # handle mismatched KV counts layer-by-layer, so the uniform
        # guarantee does not apply and the check is skipped for them.
        if self._runner.kv_heads_per_layer is None:
            self._model_adapter.require_uniform_kv_heads(
                self._runner.model_args,
                self._runner.num_kv_heads,
            )

    def scheduler_memory_reporting_mode(
        self,
    ) -> Literal[
        "paged_attention_layout_budget",
        "pooling_no_kv",
    ]:
        """Return which scheduler memory-reporting mode worker should use."""
        pooling_backend = self._runner._pooling_backend
        if (
            pooling_backend is not None
            and not pooling_backend.capabilities.uses_kv_cache
        ):
            return "pooling_no_kv"
        return "paged_attention_layout_budget"

    def _hybrid_plan(self) -> HybridRuntimePlan:
        """Return the resolved hybrid plan, failing fast if lifecycle skipped it."""
        plan = self._runner.hybrid_runtime_plan
        if plan is None:
            raise RuntimeError(
                "hybrid model has no resolved hybrid_runtime_plan; "
                "ModelLifecycle.resolve_model_dims must run before cache sizing"
            )
        return plan

    def _uses_grouped_attention(self) -> bool:
        """Return whether the scheduler keeps distinct attention-window groups."""
        if self._runner.is_hybrid:
            return True
        sliding_windows = self._runner.sliding_window_per_layer
        vllm_config = self._runner.vllm_config
        return (
            # Mixed attention windows need grouped allocation even when all
            # layers have the same head geometry (for example, OLMo 3).
            sliding_windows is not None
            and self._runner._yoco_cache_mapping is None
            and not self._runner.is_mla
            and not self._use_turboquant(get_config())
            and self._runner.vllm_config.speculative_config is None
            and self._runner._gemma4_mtp_assistant is None
            and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and vllm_config.cache_config.num_gpu_blocks_override is None
            and any(window >= 0 for window in sliding_windows)
            and any(window < 0 for window in sliding_windows)
        )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Build the scheduler-visible KV cache specification."""
        pooling_backend = self._runner._pooling_backend
        if (
            pooling_backend is not None
            and not pooling_backend.capabilities.uses_kv_cache
        ):
            return {}

        self._require_supported_per_layer_shapes()
        block_size = self._runner.cache_config.block_size
        torch_dtype = MLX_TO_TORCH_DTYPE[self._require_kv_cache_dtype()]
        config = get_config()
        use_turboquant = self._use_turboquant(config)

        kv_heads, head_dims = self._cache_layer_shapes(self._runner.num_layers)
        # Under YOCO KV sharing only the leading ``num_cache_layers`` layers own
        # a cache; the trailing ones reuse it (see ``_cache_layer_mapping``, whose
        # mapping assigns the owners first).  Emit no spec for the sharers, so
        # the engine sizes against the layers that were actually allocated --
        # the same way upstream expresses sharing by omission in
        # ``GPUModelRunner.get_kv_cache_spec``.
        num_spec_layers = self._runner.num_layers
        if self._runner._yoco_cache_mapping is not None:
            num_spec_layers, _ = self._runner._yoco_cache_mapping
        specs: dict[str, KVCacheSpec] = {}
        use_grouped_attention = self._uses_grouped_attention()

        def attention_spec(layer_idx: int) -> KVCacheSpec:
            return self._attention_layer_spec(
                layer_idx,
                block_size=block_size,
                num_kv_heads=kv_heads[layer_idx],
                head_dim=head_dims[layer_idx],
                torch_dtype=torch_dtype,
                use_turboquant=use_turboquant,
                config=config,
                use_grouped_attention=use_grouped_attention,
            )

        if self._runner.is_hybrid:
            hybrid_plan = self._hybrid_plan()
            state_spec = self._state_layer_spec(hybrid_plan)
            # Wider index pages would change the prefix lookup granularity
            # and the connector's transfer unit. Keep both layouts intact.
            pack_index = (
                hybrid_plan.qsa_indexer is not None
                and not self._runner.cache_config.enable_prefix_caching
                and getattr(self._runner.vllm_config, "kv_transfer_config", None)
                is None
                and envs.VLLM_METAL_QSA_PACK_INDEX_PAGES
            )
            for layer_idx in range(num_spec_layers):
                if hybrid_plan.layers.is_state_layer(layer_idx):
                    specs[f"layers.{layer_idx}.{hybrid_plan.family.layer_name}"] = (
                        state_spec
                    )
                elif hybrid_plan.layers.is_attention_layer(layer_idx):
                    name = f"layers.{layer_idx}.self_attn"
                    spec = attention_spec(layer_idx)
                    specs[name] = spec
                    if hybrid_plan.qsa_indexer is not None:
                        specs.update(
                            hybrid_plan.qsa_indexer.cache_specs(
                                name, spec, pack_index=pack_index
                            )
                        )
            if (
                hybrid_plan.qsa_indexer is not None
                and not pack_index
                and envs.VLLM_METAL_QSA_PACK_INDEX_PAGES
                and uses_metal_offloading(self._runner.vllm_config)
            ):
                from vllm_metal.attention.caches.qsa import pack_index_layers
                from vllm_metal.patches.qwen4_registry import is_qwen4_mtp

                # HistoryLayout uses the first two index page tails.
                mtp = is_qwen4_mtp(self._runner.vllm_config.speculative_config)
                pack_index_layers(specs, reserved=2 if mtp else 0)
            for component in hybrid_plan.auxiliary_states:
                spec = self._state_layer_spec(component)
                for layer_idx, name in zip(
                    component.layer_indices, component.cache_names, strict=True
                ):
                    if layer_idx < num_spec_layers:
                        specs[name] = spec
        else:
            for layer_idx in range(num_spec_layers):
                specs[f"layers.{layer_idx}.self_attn"] = attention_spec(layer_idx)

        specs.update(
            self._draft_layer_specs(block_size=block_size, torch_dtype=torch_dtype)
        )
        if self._runner._drafter is not None:
            specs.update(self._runner._drafter.kv_specs(block_size))
        return specs

    def _state_layer_spec(self, plan: StateCachePlan) -> MambaSpec:
        """Build the scheduler-visible spec shared by a state component."""
        cache_config = self._runner.cache_config
        mamba_block_size = cache_config.mamba_block_size
        # Upstream resolves this during config setup and asserts it here.
        assert mamba_block_size is not None
        spec = plan.state_cache_spec(
            mamba_block_size=mamba_block_size,
            page_size_padded=cache_config.mamba_page_size_padded,
            mamba_cache_mode=cache_config.mamba_cache_mode,
        )
        from vllm_metal.config import QWEN4_GDN_SCAN_ROWS
        from vllm_metal.patches.qwen4_registry import is_qwen4_dflash

        config = getattr(self._runner, "vllm_config", None)
        if (
            cache_config.mamba_cache_mode == "align"
            and getattr(cache_config, "prefix_match_unit", None)
            and is_qwen4_dflash(getattr(config, "speculative_config", None))
            and hasattr(spec, "prefill_checkpoint_alignment")
            and cache_config.prefix_match_unit % QWEN4_GDN_SCAN_ROWS == 0
        ):
            return replace(
                spec,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=QWEN4_GDN_SCAN_ROWS,
            )
        return spec

    def _attention_layer_spec(
        self,
        layer_idx: int,
        *,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        torch_dtype: torch.dtype,
        use_turboquant: bool,
        config: MetalConfig,
        use_grouped_attention: bool,
    ) -> KVCacheSpec:
        """Build the scheduler-visible spec for one attention layer."""
        if use_turboquant:
            return _build_turboquant_attention_spec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                k_quant=config.k_quant,
                v_quant=config.v_quant,
            )
        # MLA stores one latent vector per token; its spec encodes that shape.
        if self._runner.is_mla:
            return MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_dim,
                dtype=torch_dtype,
            )
        if use_grouped_attention:
            return self._build_attention_spec(
                layer_idx=layer_idx,
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                torch_dtype=torch_dtype,
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            dtype=torch_dtype,
        )

    def _draft_layer_specs(
        self, *, block_size: int, torch_dtype: torch.dtype
    ) -> dict[str, KVCacheSpec]:
        """Scheduler-visible spec for the draft model's KV-cache group.

        Draft models must be plain transformers (no sliding window / MLA /
        hybrid) -- enforced at startup by ``resolve_draft_dims`` -- so a
        uniform ``FullAttentionSpec`` per layer under distinct synthetic names
        is enough to let the scheduler size the draft's KV cache.
        """
        draft_dims = self._runner._draft_dims
        if draft_dims is None:
            return {}
        return {
            f"draft_layers.{layer_idx}.self_attn": FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=draft_dims.num_kv_heads,
                head_size=draft_dims.head_dim,
                dtype=torch_dtype,
            )
            for layer_idx in range(draft_dims.num_layers)
        }

    def _build_attention_spec(
        self,
        layer_idx: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        torch_dtype: torch.dtype,
    ) -> FullAttentionSpec | SlidingWindowSpec:
        """Build the scheduler spec for one standard attention cache layer."""
        sliding_windows = self._runner.sliding_window_per_layer
        if sliding_windows is not None and sliding_windows[layer_idx] >= 0:
            return SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_dim,
                dtype=torch_dtype,
                sliding_window=sliding_windows[layer_idx],
            )
        return FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            dtype=torch_dtype,
        )

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Bind layout-driven caches from the final engine configuration."""
        runtime = self._runner.paged_attention_runtime
        pooling_backend = self._runner._pooling_backend
        if (
            pooling_backend is not None
            and not pooling_backend.capabilities.uses_kv_cache
        ):
            if kv_cache_config.kv_cache_groups or kv_cache_config.kv_cache_tensors:
                raise ValueError(
                    "Metal encoder pooling does not use KV cache, but vLLM "
                    "returned a non-empty KV cache config."
                )
            logger.info("Encoder pooling: no KV cache initialized.")
            return

        if runtime is not None:
            raise RuntimeError(
                "upstream storage must be initialized after cache planning"
            )
        self._initialize_upstream_storage(kv_cache_config)
        logger.info(
            "KV cache config received: %d grouped blocks "
            "(MLX layout initialized from vLLM config)",
            kv_cache_config.num_blocks,
        )

    def _initialize_upstream_storage(self, kv_cache_config: KVCacheConfig) -> None:
        self.validate_paged_attention_support()
        drafter = self._runner._drafter
        if isinstance(drafter, QwenMTPProposer):
            # All layer views alias the same physical allocation.
            target_bytes = kv_cache_config.kv_cache_tensors[0].size
            drafter.cache_budget.bind_target(target_bytes)
            logger.info(
                "Qwen MTP KV backing: %d bytes target, %d bytes available "
                "for request-local draft KV (combined budget %d bytes)",
                target_bytes,
                drafter.cache_budget.limit_bytes,
                drafter.cache_budget.total_bytes,
            )
        if self._runner.is_hybrid:
            runtime = self._build_hybrid_backend()
            runtime.initialize_from_config(kv_cache_config)
            runtime.patch_model(self._runner.model)
            self._runner.install_paged_attention_runtime(
                runtime, block_size=self._runner.cache_config.block_size
            )
            self._runner.install_drafter()
            return
        model_layer_names = self._attention_layer_names()
        runtime = (
            self._build_mla_backend()
            if self._runner.is_mla
            else self._build_sdpa_backend(
                block_size=self._runner.cache_config.block_size
            )
        )
        runtime.initialize_from_config(kv_cache_config, model_layer_names)
        n_patched = runtime.patch_model(self._runner.model)
        block_size = runtime.kv_group_block_sizes()[0]
        self.install_gemma4_mtp_kv_sharing(runtime, block_size=block_size)
        self._runner.install_paged_attention_runtime(runtime, block_size=block_size)
        from vllm_metal.v1.draft_model_proposer import DraftModelProposer

        if isinstance(drafter, DraftModelProposer):
            drafter.bind_paged_cache(
                storage=runtime.storage,
                kv_cache_config=kv_cache_config,
                dtype=self._require_kv_cache_dtype(),
                target_max_model_len=self._runner.model_config.max_model_len,
            )
        elif drafter is not None and (drafter_specs := drafter.kv_specs(block_size)):
            groups = self._scheduler_group_indices_for_layers(
                kv_cache_config, tuple(drafter_specs)
            )
            if len(groups) != 1:
                raise NotImplementedError(
                    f"{type(drafter).__name__} layers must share one scheduler KV group"
                )
            drafter.bind_cache(
                runtime.storage,
                group_index=groups[0],
                max_model_len=self._runner.model_config.max_model_len,
            )
        self._runner.install_drafter()
        try_enable_gemma4_yoco_fast_prefill(
            self._runner.model,
            self._runner.model_args,
            num_paged_layers=n_patched,
        )

    def _scheduler_group_indices_for_layers(
        self,
        kv_cache_config: KVCacheConfig,
        layer_names: tuple[str, ...],
    ) -> tuple[int, ...]:
        layer_set = set(layer_names)
        layer_to_group: dict[str, int] = {}
        for group_index, group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in group.layer_names:
                if layer_name in layer_set:
                    layer_to_group[layer_name] = group_index

        missing = layer_set - set(layer_to_group)
        if missing:
            raise ValueError(
                "KV cache config is missing scheduler groups for layers: "
                f"{', '.join(sorted(missing))}"
            )
        return tuple(dict.fromkeys(layer_to_group[name] for name in layer_names))

    def _attention_layer_names(self) -> tuple[str, ...]:
        num_layers, _ = self._cache_layer_mapping()
        return tuple(f"layers.{layer_idx}.self_attn" for layer_idx in range(num_layers))

    def get_cache_block_size_bytes(self) -> int:
        """Return the attention storage that grows with each logical block."""
        specs = self.get_kv_cache_spec()
        drafter = self._runner._drafter
        if drafter is not None:
            # Preserve the estimate's exclusion of block-drafter storage.
            for name in drafter.kv_specs(self._runner.cache_config.block_size):
                del specs[name]
        # vLLM allocates one circular buffer per request for the raw QSA
        # group. Charging its padded page again on every block starves the
        # draft cache. Keep the ring in the scheduler's specs and actual
        # target backing, just like the other fixed per-request states.
        return sum(
            spec.page_size_bytes
            for spec in specs.values()
            if isinstance(spec, AttentionSpec)
            and not isinstance(spec, CircularBufferSpec)
        )

    def install_gemma4_mtp_kv_sharing(
        self,
        backend: PagedAttentionRuntime,
        *,
        block_size: int,
    ) -> None:
        """Wire Gemma4 MTP assistant layers to the target paged KV cache."""
        assistant = self._runner._gemma4_mtp_assistant
        if assistant is None:
            return
        if not isinstance(backend, SDPAPagedAttentionRuntime):
            raise NotImplementedError(
                "Gemma4 MTP assistant KV sharing requires the SDPA paged "
                "attention backend on Metal."
            )
        target_metadata = Gemma4MTPTargetMetadata.from_model_args(
            self._runner.model_args
        )
        self._runner._gemma4_mtp_assistant = assistant.with_target_kv_sharing(
            target_metadata=target_metadata,
            target_kv_cache=backend.kv_cache,
            block_size=block_size,
            group_block_sizes=backend.kv_group_block_sizes(),
        )

    def _build_hybrid_backend(self) -> HybridPagedAttentionRuntime:
        self._reject_turboquant_for_mla()
        return HybridPagedAttentionRuntime(
            hybrid_plan=self._hybrid_plan(),
            dtype=self._require_kv_cache_dtype(),
            mamba_cache_mode=self._runner.cache_config.mamba_cache_mode,
            qwen4_mtp_max_seqs=self._runner._spec_decode_controller.qwen4_mtp_max_seqs,
            kv_residency=self._runner.kv_residency,
        )

    def _build_mla_backend(self) -> MLAPagedAttentionRuntime:
        self._reject_turboquant_for_mla()
        return MLAPagedAttentionRuntime()

    def _reject_turboquant_for_mla(self) -> None:
        if self._runner.is_mla and get_config().turboquant:
            raise NotImplementedError(
                "TurboQuant is not supported for MLA models. "
                "Disable `turboquant` in --additional-config or select a "
                "non-MLA model."
            )

    def _build_sdpa_backend(self, block_size: int) -> SDPAPagedAttentionRuntime:
        num_layers, cache_idx_map = self._cache_layer_mapping()
        # YOCO's ``build_yoco_cache_mapping`` assigns the first
        # ``num_cache_layers`` model layers identity-style (``mapping[i] = i``),
        # so slicing the first ``num_cache_layers`` entries of the full
        # per-model-layer list yields the correct window for each cache slot.
        # Shared layers then retrieve the right window via ``cache_idx_map``,
        # which points back to a same-type unique layer by construction.
        sw = self._runner.sliding_window_per_layer
        sw_list = sw[:num_layers] if sw is not None else None
        return SDPAPagedAttentionRuntime(
            block_size=block_size,
            dtype=self._require_kv_cache_dtype(),
            cache_idx_map=cache_idx_map,
            sliding_window_per_layer=sw_list,
        )

    def _cache_layer_shapes(self, num_cache_layers: int) -> tuple[list[int], list[int]]:
        """Build per-cache-layer ``(kv_heads, head_dim)`` lists.

        When the runner has per-layer shape lists, extract the first
        ``num_cache_layers`` entries (which correspond to the unique
        layers for YOCO models). Otherwise use the model's uniform shape
        for every cache layer.
        """
        kv_heads = self._runner.kv_heads_per_layer
        head_dims = self._runner.head_dim_per_layer
        if kv_heads is not None and head_dims is not None:
            return kv_heads[:num_cache_layers], head_dims[:num_cache_layers]
        return (
            [self._runner.num_kv_heads] * num_cache_layers,
            [self._runner.head_dim] * num_cache_layers,
        )

    def _require_supported_per_layer_shapes(self) -> None:
        """Reject unsupported per-layer KV shape combinations early."""
        kv_heads = self._runner.kv_heads_per_layer
        head_dims = self._runner.head_dim_per_layer
        if (kv_heads is None) != (head_dims is None):
            raise ValueError(
                "kv_heads_per_layer and head_dim_per_layer must be set together."
            )
        if kv_heads is None:
            return
        if get_config().turboquant:
            raise NotImplementedError(
                "TurboQuant with per-layer KV shapes is not yet supported."
            )
        if self._runner.is_hybrid:
            raise NotImplementedError(
                "Per-layer KV shapes with hybrid models require "
                "SDPA-layer index remapping, which is not yet implemented."
            )

    def _use_turboquant(self, config: MetalConfig) -> bool:
        # Hybrid models with standard attention compress their SDPA layers too,
        # so every sizing path must agree with the runtime layout. Hybrid MLA
        # is excluded here and rejected when its backend is built.
        return bool(config.turboquant and not self._runner.is_mla)

    def _cache_layer_mapping(self) -> tuple[int, dict[int, int] | None]:
        if self._runner._yoco_cache_mapping is None:
            return self._runner.num_kv_cache_layers, None

        num_cache_layers, cache_idx_map = self._runner._yoco_cache_mapping
        logger.info(
            "YOCO KV sharing: %d unique cache layers (reduced from %d total)",
            num_cache_layers,
            self._runner.num_layers,
        )
        return num_cache_layers, cache_idx_map

    def _require_kv_cache_dtype(self) -> mx.Dtype:
        if self._runner.kv_cache_dtype is None:
            raise RuntimeError("KV cache dtype not initialized; load_model() first")
        return self._runner.kv_cache_dtype


@dataclass(frozen=True, slots=True)
class _PLETargetPlan:
    initial_bytes: int
    growth_bytes: int
    admission_bytes: int | None

    def limit_prefix_storage(self, budget: int, available: int) -> int:
        # Auto length is resolved by the engine after KV sizing. Do not
        # shorten its context to reserve room for a file-backed working set.
        if self.admission_bytes is None:
            return budget
        return min(budget, max(self.admission_bytes, available))


class WorkerCachePlanner:
    """Worker-owned cache budgeting and paged-attention setup."""

    def __init__(self, worker: MetalWorker) -> None:
        self._worker = worker

    def get_model_memory_usage(self) -> int:
        """Return current model memory usage in bytes."""
        mx.eval(mx.array([0]))
        return mx.get_active_memory()

    def _ple_target_plan(self, *, share_batch: bool = False) -> _PLETargetPlan:
        """Size initial residency, private growth and independent full prompts."""
        from vllm.v1.core.kv_cache_planning import (
            DefaultKVCacheConfigBuilder,
            _max_memory_usage_bytes_from_groups,
            _pool_bytes_per_block_from_builder,
        )

        config = self._worker.vllm_config
        groups = self._cache_groups()
        builder = DefaultKVCacheConfigBuilder()
        sched = config.scheduler_config
        # vLLM charges the padded groups, including recurrent and circular
        # states. Sharing the prefix does not share the active tails.
        peer = copy(config)
        peer.model_config = copy(config.model_config)
        peer.model_config.max_model_len = min(
            config.model_config.max_model_len, sched.max_num_batched_tokens
        )
        if share_batch and sched.max_num_seqs > 1:
            # One prefill budget across the private tails. Round each tail
            # separately to retain its own recurrent and circular pages.
            peer.model_config.max_model_len = cdiv(
                peer.model_config.max_model_len, sched.max_num_seqs - 1
            )
        window = _max_memory_usage_bytes_from_groups(builder, peer, groups)
        # With --max-model-len auto the engine still needs room to choose
        # a length. Do not insist on the full checkpoint context.
        primary = (
            window
            if config.model_config.original_max_model_len == -1
            else _max_memory_usage_bytes_from_groups(builder, config, groups)
        )
        null = _pool_bytes_per_block_from_builder(builder, config, groups)
        peers = sched.max_num_seqs - 1
        return _PLETargetPlan(
            initial_bytes=primary + peers * window + null,
            growth_bytes=max(1, peers) * window,
            admission_bytes=(
                None
                if config.model_config.original_max_model_len == -1
                else primary * sched.max_num_seqs + null
            ),
        )

    def _ple_kv_budget(self, plan: _PagedAttentionPlan) -> tuple[int, int]:
        """Apply a soft working-set limit inside the probed allocation."""
        config = self._worker.vllm_config
        runner = self._worker.model_runner
        mapped = getattr(runner, "ple_mapped_bytes", 0)
        budget = plan.kv_budget
        if (
            not mapped
            or plan.explicit_kv_budget is not None
            or config.cache_config.num_gpu_blocks_override is not None
        ):
            return budget, 0
        physical = mx.device_info().get("memory_size", 0)
        if not physical:
            return budget, 0
        fixed = plan.model_memory + plan.overhead
        if not plan.kv_offload_pool_transient:
            fixed += plan.kv_offload_pool
        limit = _ple_working_set_limit(physical, plan.metal_limit, fixed, mapped)
        if limit >= budget:
            return budget, 0
        minimum = self._ple_target_plan().initial_bytes
        logger.info(
            "PLE working set: file=%d, fixed=%d, probed KV=%d, soft KV=%d, minimum target=%d",
            mapped,
            fixed,
            budget,
            limit,
            minimum,
        )
        return min(budget, max(minimum, limit)), minimum

    def determine_available_memory(self) -> int:
        """Return scheduler-visible available cache memory."""
        mode = self._worker.model_runner.scheduler_memory_reporting_mode()

        if mode == "stt_nominal":
            logger.info("STT model: reporting nominal memory for scheduler")
            return STT_SCHED_AVAILABLE_BYTES

        if mode == "paged_attention_layout_budget":
            overhead = self._worker.model_runner.profile_run()
            plan = self._paged_attention_plan(overhead=overhead)
            if self._worker.vllm_config.cache_config.num_gpu_blocks_override is None:
                self._validate_paged_attention_plan(plan)
            # Leave admission to vLLM: independent prompts can use the whole
            # probed pool, while a shared prefix consumes the same ids once.
            budget, minimum = self._ple_kv_budget(plan)
            runner = self._worker.model_runner
            runner.kv_residency = None
            residency = None
            if (
                plan.kv_offload_pool_transient
                and plan.explicit_kv_budget is None
                and getattr(runner, "ple_mapped_bytes", 0)
                and self._worker.vllm_config.cache_config.num_gpu_blocks_override
                is None
            ):
                residency = self._ple_target_plan(share_batch=True)
                runner.kv_residency = (residency.initial_bytes, residency.growth_bytes)
            drafter = getattr(self._worker.model_runner, "_drafter", None)
            if isinstance(drafter, QwenMTPProposer):
                # Offload and the residency probe have already sized the
                # combined KV budget. Only the target share goes to vLLM.
                planned = budget
                budget = drafter.reserve_kv_budget(
                    budget,
                    plan.per_block_bytes,
                    self._worker.vllm_config,
                    min_target_bytes=minimum,
                    max_total_bytes=plan.kv_budget,
                )
                # A target floor can push combined KV past the PLE working-set
                # limit. Return the excess from reusable buffers, not live KV.
                if minimum and (combined := drafter.cache_budget.total_bytes):
                    if combined > planned:
                        retained = max(0, overhead - (combined - planned))
                        mx.set_cache_limit(retained)
                        logger.info(
                            "PLE working set: reduced MLX buffer cache from %d to %d",
                            overhead,
                            retained,
                        )
            if residency is not None:
                # Reserve the draft exactly once. Only idle prefix space
                # above full scheduler admission can compete with mapped PLE.
                draft = (
                    drafter.cache_budget
                    if isinstance(drafter, QwenMTPProposer)
                    else None
                )
                reserved = draft.limit_bytes if draft is not None else 0
                room = (
                    plan.metal_limit
                    - plan.model_memory
                    - plan.overhead
                    - runner.ple_mapped_bytes
                    - reserved
                )
                target = residency.limit_prefix_storage(budget, room)
                if target < budget:
                    logger.info(
                        "PLE working set: limiting surplus target KV from %d to %d bytes",
                        budget,
                        target,
                    )
                    budget = target
                    if draft is not None:
                        draft.total_bytes = budget + reserved
            logger.info(
                "Upstream cache layout: reporting %.2f GB KV budget; "
                "runtime allocation deferred until vLLM KVCacheConfig",
                budget / 1e9,
            )
            return budget

        if mode == "pooling_no_kv":
            self._worker.model_runner.profile_run()
            logger.info("Encoder pooling: reporting zero KV-cache bytes")
            return 0

        raise AssertionError(f"Unknown scheduler memory reporting mode: {mode}")

    @staticmethod
    def base_kv_budget_bytes(
        metal_limit: int,
        model_memory: int,
        fraction: float,
        overhead: int,
    ) -> int:
        """Return cache bytes after model weights and execution overhead."""
        return int(metal_limit * fraction) - model_memory - overhead

    def _paged_attention_plan(self, *, overhead: int) -> _PagedAttentionPlan:
        """Build the memory plan without applying caller-specific validation."""
        explicit = getattr(
            self._worker.vllm_config.cache_config, "kv_cache_memory_bytes", None
        )
        if explicit is not None and explicit <= 0:
            raise ValueError("--kv-cache-memory-bytes must be positive")
        fraction = (
            self._memory_fraction()
            if explicit is None
            else self._worker.vllm_config.cache_config.resolved_gpu_memory_utilization
        )
        metal_limit = self._metal_limit_bytes()
        model_memory = self.get_model_memory_usage()
        per_block_bytes = self._worker.get_cache_block_size_bytes()
        # Memory the engine will allocate later out of the same free pool: the
        # TurboQuant prefill workspace is reserved before KV sizing and held
        # while serving, so the probe's free-memory reading does not include it.
        future_reserved_bytes = 0
        if get_config().turboquant:
            # Profiling precedes paged-cache binding, so it cannot observe
            # materialized TQ histories. Reserve the admission limit once,
            # inside gpu_memory_utilization, before upstream allocates KV.
            workspace = self._worker.model_runner.tq_prefill_workspace_bytes
            overhead += workspace
            future_reserved_bytes = workspace
            if workspace:
                logger.info_once(
                    "TurboQuant prefill: reserving %.2f MiB within the Metal "
                    "memory budget before KV sizing.",
                    workspace / 2**20,
                )
        if get_config().moe_expert_cache_bytes:
            # Experts stream in after profiling: the cache plus one layer of
            # experts stacked for a forward.
            expert_bytes = self._worker.model_runner.moe_expert_reserved_bytes
            overhead += expert_bytes
            future_reserved_bytes += expert_bytes
        usable_metal = int(metal_limit * fraction)
        kv_budget = (
            explicit
            if explicit is not None
            else self.base_kv_budget_bytes(
                metal_limit,
                model_memory,
                fraction,
                overhead,
            )
        )
        # Size automatic staging once, after the probe. Its pages are released
        # between transfers, so they need no reservation against automatic KV.
        # Explicit KV bytes retain the probe's check for the full host pool.
        extra = self._kv_offload_extra()
        automatic_pool = extra.get(AUTO_POOL_KEY) is True
        transient = automatic_pool and explicit is None and uses_staging(extra)
        if transient:
            reserved_pool = 0
        elif automatic_pool:
            reserved_pool = self._resolve_kv_offload_pool(
                extra, kv_budget, per_block_bytes
            )
        else:
            reserved_pool = max(0, int(extra.get("cpu_bytes_to_use", 0)))
        if explicit is None:
            kv_budget -= reserved_pool
        else:
            logger.info(
                "Paged attention: using --kv-cache-memory-bytes=%d (%.2fGB), overriding "
                "--gpu-memory-utilization. Weights, activations and the offload "
                "host pool need additional memory.",
                explicit,
                explicit / 1e9,
            )
        plan, room = self._probe_committed_pool(
            _PagedAttentionPlan(
                fraction=fraction,
                metal_limit=metal_limit,
                usable_metal=usable_metal,
                model_memory=model_memory,
                overhead=overhead,
                per_block_bytes=per_block_bytes,
                kv_budget=kv_budget,
                kv_offload_pool=reserved_pool,
                kv_offload_pool_auto=automatic_pool,
                kv_offload_pool_transient=transient,
                explicit_kv_budget=explicit,
            ),
            future_reserved_bytes=future_reserved_bytes,
        )
        if transient:
            pool = self._resolve_kv_offload_pool(
                extra, plan.kv_budget, per_block_bytes, transient=True
            )
            return replace(plan, kv_offload_pool=pool)
        if automatic_pool and room is not None and reserved_pool:
            # The probe shrank only the KV cache. Re-cap an automatic pool
            # against the room the probe sees for KV cache and pool.
            pool = self._recap_kv_offload_pool(
                extra, room, reserved_pool, per_block_bytes
            )
            if pool < reserved_pool:
                plan = replace(
                    plan,
                    kv_budget=room - pool,
                    kv_offload_pool=pool,
                )
        return plan

    def _kv_offload_extra(self) -> dict:
        """Connector config of a Metal host pool, empty for other connectors."""
        vllm_config = self._worker.vllm_config
        if not uses_metal_offloading(vllm_config):
            return {}
        assert vllm_config.kv_transfer_config is not None
        return vllm_config.kv_transfer_config.kv_connector_extra_config or {}

    def _auto_pool_limits(self, extra: dict, per_block_bytes: int) -> _AutoPoolLimits:
        """Size the host pool and the separate GPU reservation for one request."""
        vllm_config = self._worker.vllm_config
        cache_config = vllm_config.cache_config
        block_size = cache_config.block_size
        model_config = vllm_config.model_config
        if model_config.is_hybrid:
            offload, layout = self._hybrid_offload_geometry
            per_block_bytes = offload.worker_kv_bytes_per_block
            blocks_per_chunk = offload.cache.blocks_per_chunk
        else:
            offload = None
            blocks_per_chunk = _offload_blocks_per_chunk(extra, block_size)
        chunk_bytes = aligned_chunk_bytes(per_block_bytes, blocks_per_chunk)
        min_pool = (
            hybrid_pool_bytes(vllm_config, offload, prefill_only=True)
            if offload is not None
            else chunk_bytes
        )

        fixed_length = (
            getattr(model_config, "original_max_model_len", None) != -1
            and cache_config.num_gpu_blocks_override is None
        )
        if fixed_length and uses_staging(extra):
            # A restore promotes the entire prefix before the worker can read it.
            chunks = (
                request_chunk_count(offload, model_config.max_model_len)
                if offload is not None
                else cdiv(model_config.max_model_len, block_size * blocks_per_chunk)
            )
            return _AutoPoolLimits(
                chunks * chunk_bytes, min_pool, staging_chunk_bytes=chunk_bytes
            )

        # Only a shared budget needs room for a request and vLLM's null block.
        request = 0
        explicit = getattr(cache_config, "kv_cache_memory_bytes", None)
        if fixed_length and explicit is None:
            if offload is not None:
                request_blocks = 1 + sum(
                    cdiv(
                        group.kv_cache_spec.max_memory_usage_bytes(vllm_config),
                        group.kv_cache_spec.page_size_bytes,
                    )
                    for group in layout.kv_cache_groups
                )
            else:
                request_blocks = cdiv(model_config.max_model_len, block_size) + 1
            request = request_blocks * per_block_bytes

        if offload is not None and "cpu_bytes_to_use" not in extra:
            target = hybrid_pool_bytes(vllm_config, offload)
        else:
            target = int(extra.get("cpu_bytes_to_use", 0))
        return _AutoPoolLimits(target, min_pool, request)

    def _cache_groups(self):
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        return get_kv_cache_groups(
            self._worker.vllm_config, self._worker.model_runner.get_kv_cache_spec()
        )

    @cached_property
    def _hybrid_offload_geometry(self):
        """Resolve padded groups without allocating KV tensors."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            build_offloading_config,
        )
        from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups

        config = self._worker.vllm_config
        groups = self._cache_groups()
        layout = get_kv_cache_config_from_groups(
            config,
            groups,
            sum(
                group.kv_cache_spec.page_size_bytes * len(group.layer_names)
                for group in groups
            ),
        )
        return build_offloading_config(config, layout), layout

    def _resolve_kv_offload_pool(
        self,
        extra: dict,
        kv_budget: int,
        per_block_bytes: int,
        *,
        transient: bool = False,
    ) -> int:
        """Write the automatic size to the config shared by worker and scheduler."""
        limits = self._auto_pool_limits(extra, per_block_bytes)
        if kv_budget <= 0:
            # Leave the pool out of the error breakdown. A block override
            # can still start and needs the deferred hybrid default.
            extra.setdefault("cpu_bytes_to_use", limits.target)
            return 0
        new_pool = limits.size(kv_budget)
        if limits.staging_chunk_bytes:
            logger.info(
                "KV offloading host pool has a transient staging limit of %.2f GiB "
                "(%d chunks). Persisted pages are released after each transfer.",
                new_pool / 2**30,
                new_pool // limits.staging_chunk_bytes,
            )
        elif not transient and kv_budget - new_pool < limits.request <= kv_budget:
            # vLLM reports a request too large even without offloading.
            raise ValueError(
                _no_room_message(kv_budget, limits.request, limits.minimum)
            )
        elif new_pool != limits.target:
            logger.info(
                "KV offloading host pool set to %.2f GiB (default %.2f GiB) to "
                "fit the KV budget and host chunk size; pass --kv-offloading-size "
                "to set it",
                new_pool / 2**30,
                limits.target / 2**30,
            )
        extra["cpu_bytes_to_use"] = new_pool
        return new_pool

    def _recap_kv_offload_pool(
        self, extra: dict, total: int, pool: int, per_block_bytes: int
    ) -> int:
        """Cap an automatic pool again after the commit probe shrank the budget.

        ``total`` is the room the probe sees for KV cache and pool together.
        The pool only shrinks. If one request and the smallest pool do not
        fit, startup fails and says the machine is paging.
        """
        limits = self._auto_pool_limits(extra, per_block_bytes)
        new_pool = min(pool, limits.size(total))
        if limits.request and total - new_pool < limits.request:
            raise ValueError(_paging_message(total, limits.request, limits.minimum))
        if total < new_pool:
            # No request reserved (--max-model-len -1 or a block override) and
            # not even one chunk fits. Plan validation, or vLLM with the
            # override, decides as without the re-cap.
            return pool
        if new_pool < pool:
            logger.warning(
                "KV offloading host pool cut from %.2f to %.2f GB after the "
                "commit probe; the KV cache gets the difference, %.2f GB, "
                "in place of the size logged above",
                pool / 1e9,
                new_pool / 1e9,
                (total - new_pool) / 1e9,
            )
            extra["cpu_bytes_to_use"] = new_pool
        return new_pool

    def _probe_committed_pool(
        self, plan: _PagedAttentionPlan, *, future_reserved_bytes: int = 0
    ) -> tuple[_PagedAttentionPlan, int | None]:
        """Check the plan against the machine before serving starts.

        The budget follows ``--gpu-memory-utilization`` against Metal's
        recommended working set, which knows nothing about what else is using
        the machine. Requesting residency can bring the full pool into RAM.
        Forcing a sample resident before allocation tests for pressure while the
        answer is still cheap to act on, and it costs no RSS because
        ``probe_commit`` drops the sample again.

        Only paging is acted on. Free memory below the plan is reported.

        Also returns the room the probe sees for KV cache and pool together
        when it shrank the plan, else None.
        """
        if not envs.VLLM_METAL_KV_COMMIT_PROBE or plan.kv_budget <= 0:
            return plan, None

        # Automatic staging is sized after this check and reserves zero here.
        other_reserved_bytes = future_reserved_bytes
        future_reserved_bytes += plan.kv_offload_pool

        # Release reusable warmup buffers before probing. They can otherwise
        # force compression during the sample even on an idle machine. Keep
        # charging them as future workspace, never as extra KV capacity.
        if plan.kv_offload_pool_transient and getattr(
            self._worker.model_runner, "ple_mapped_bytes", 0
        ):
            reusable = min(plan.overhead, mx.get_cache_memory())
            if reusable:
                mx.clear_cache()
                future_reserved_bytes += reusable
        probe = probe_commit(min(plan.kv_budget, KV_COMMIT_SAMPLE_BYTES))
        reserve_bytes = _system_reserve(plan.metal_limit)
        logger.info(
            "KV commit probe: %s; holding back %.2f GB for the rest of the machine%s",
            probe.describe(),
            reserve_bytes / 1e9,
            (
                f" and {future_reserved_bytes / 1e9:.2f} GB the engine holds later"
                if future_reserved_bytes
                else ""
            ),
        )

        fit = kv_pool_bytes_after_probe(
            plan.kv_budget,
            probe,
            reserve_bytes=reserve_bytes,
            future_reserved_bytes=future_reserved_bytes,
            swap_tolerance_bytes=kv_swap_tolerance_bytes(probe.probed_bytes),
        )
        if fit >= plan.kv_budget:
            if plan.kv_budget > probe.available_before:
                logger.warning(
                    "KV commit probe: the pool (%.2f GB) is larger than this "
                    "machine's free memory (%.2f GB). Making the full pool "
                    "resident can cause compression or swapping. %s",
                    plan.kv_budget / 1e9,
                    probe.available_before / 1e9,
                    probe.describe(),
                )
            return plan, None

        if plan.explicit_kv_budget is not None:
            # The pool is held back above, so a smaller one makes room.
            lower = "Lower that value"
            if plan.user_sized_pool:
                lower += " or --kv-offloading-size"
            raise ValueError(
                "KV commit probe: the machine paged memory out while testing "
                f"--kv-cache-memory-bytes={plan.explicit_kv_budget} "
                f"({plan.explicit_kv_budget / 1e9:.2f}GB). Refusing to "
                f"silently shrink an explicit budget. {lower}, or free "
                f"memory before retrying. {probe.describe()}"
            )

        # Keep the unrounded fit as the budget: vLLM picks its own grouped
        # layout from the bytes it is handed, so rounding here to the dense
        # per-block estimate would throw away capacity the layout can use.
        num_blocks = fit // plan.per_block_bytes
        logger.warning(
            "Paged attention: KV cache sized down from %.2f GB to %.2f GB "
            "(%d blocks): the machine paged memory out to back a sample, so it "
            "cannot hold what --gpu-memory-utilization=%.2f asks for. %s",
            plan.kv_budget / 1e9,
            fit / 1e9,
            num_blocks,
            plan.fraction,
            probe.describe(),
        )
        # The room for KV cache and pool together. Unlike ``fit`` it is not
        # floored by the pool, so an automatic pool can be re-capped even when
        # the pool alone fills it.
        room = probe.available_before - reserve_bytes - other_reserved_bytes
        return (
            replace(plan, kv_budget=fit, sized_down_by_probe=True),
            max(0, room),
        )

    def _validate_paged_attention_plan(self, plan: _PagedAttentionPlan) -> None:
        if plan.kv_budget <= 0:
            raise ValueError(
                "Paged attention: not enough Metal memory for KV cache. "
                f"{plan.format_breakdown()}. {plan.format_mitigations()}"
            )

    def _memory_fraction(self) -> float:
        """Resolve the paged KV memory fraction from ``--gpu-memory-utilization``."""
        fraction = self._worker.vllm_config.cache_config.resolved_gpu_memory_utilization
        logger.info(
            "Paged attention: using --gpu-memory-utilization=%.2f",
            fraction,
        )
        return fraction

    def _metal_limit_bytes(self) -> int:
        device_info = mx.device_info()
        metal_limit = int(device_info.get("max_recommended_working_set_size", 0))
        if metal_limit <= 0:
            raise RuntimeError(
                "Paged attention: mx.device_info() did not return "
                "max_recommended_working_set_size. "
                "Ensure MLX is up to date and running on Apple Silicon. "
                f"Reported device_info keys: {list(device_info.keys())}"
            )
        return metal_limit
