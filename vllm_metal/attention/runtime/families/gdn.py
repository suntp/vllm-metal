# SPDX-License-Identifier: Apache-2.0
"""GDN linear-attention state family (Qwen3.5 / Qwen3.6, Qwen3-Next)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.impls.linear import (
    GDNPagedAttentionWrapper,
    is_linear_attention,
)
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    HybridLayerPlan,
    HybridRuntimePlan,
    LayerRole,
    RecurrentStateGeometry,
    StateFamilySpec,
)


@dataclass(frozen=True, slots=True)
class GDNHybridConfig:
    """GDN dims; local heads are resolved before building state geometry."""

    full_attention_interval: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_dim: int

    @classmethod
    def from_model_args(cls, model_args: Mapping[str, Any]) -> GDNHybridConfig:
        try:
            return cls(
                full_attention_interval=model_args["full_attention_interval"],
                num_key_heads=model_args["linear_num_key_heads"],
                num_value_heads=model_args["linear_num_value_heads"],
                key_head_dim=model_args["linear_key_head_dim"],
                value_head_dim=model_args["linear_value_head_dim"],
                conv_kernel_dim=model_args["linear_conv_kernel_dim"],
            )
        except KeyError as exc:
            raise ValueError(
                f"GDN hybrid model args are missing required {exc.args[0]!r}."
            ) from exc

    def __post_init__(self) -> None:
        invalid_fields = [
            f"{name}={value!r}"
            for name, value in (
                ("full_attention_interval", self.full_attention_interval),
                ("linear_num_key_heads", self.num_key_heads),
                ("linear_num_value_heads", self.num_value_heads),
                ("linear_key_head_dim", self.key_head_dim),
                ("linear_value_head_dim", self.value_head_dim),
                ("linear_conv_kernel_dim", self.conv_kernel_dim),
            )
            if type(value) is not int or value <= 0
        ]
        if invalid_fields:
            raise ValueError(
                "GDN hybrid model args must be positive integers; invalid "
                f"{', '.join(invalid_fields)}."
            )

    def layer_roles(self, num_layers: int) -> tuple[LayerRole, ...]:
        interval = self.full_attention_interval
        if not 2 <= interval <= num_layers:
            raise ValueError(
                "GDN hybrid requires 2 <= full_attention_interval <= num_layers so "
                "the model keeps both attention and state layers, got "
                f"full_attention_interval={interval} with num_layers={num_layers}."
            )
        return tuple(
            ATTENTION_LAYER if (i + 1) % interval == 0 else STATE_LAYER
            for i in range(num_layers)
        )

    def with_local_heads(self, layers: Sequence[Any], tp_size: int) -> GDNHybridConfig:
        """Validate sharded modules against global args, then retain local heads."""
        roles = self.layer_roles(len(layers))
        global_dims = (
            self.num_key_heads,
            self.num_value_heads,
            self.key_head_dim,
            self.value_head_dim,
            self.conv_kernel_dim,
            self.state_geometry().conv_dim,
        )
        for index, (layer, role) in enumerate(zip(layers, roles, strict=True)):
            if layer.is_linear != (role == STATE_LAYER):
                raise ValueError(
                    f"GDN layer {index} does not match the hybrid topology"
                )
            if role != STATE_LAYER:
                continue
            attn = layer.linear_attn
            if (
                attn.num_k_heads * tp_size,
                attn.num_v_heads * tp_size,
                attn.head_k_dim,
                attn.head_v_dim,
                attn.conv_kernel_size,
                attn.conv_dim * tp_size,
            ) != global_dims:
                raise ValueError(
                    f"GDN layer {index} local geometry does not match global args "
                    f"at TP={tp_size}"
                )
        first = layers[roles.index(STATE_LAYER)].linear_attn
        return replace(
            self, num_key_heads=first.num_k_heads, num_value_heads=first.num_v_heads
        )

    def state_geometry(self) -> RecurrentStateGeometry:
        return RecurrentStateGeometry(
            conv_kernel_dim=self.conv_kernel_dim,
            # GDN packs q/k at key_dim and v at value_dim into one conv stream.
            conv_dim=self.num_key_heads * self.key_head_dim * 2
            + self.num_value_heads * self.value_head_dim,
            num_v_heads=self.num_value_heads,
            value_head_dim=self.value_head_dim,
            key_head_dim=self.key_head_dim,
        )


# mlx-lm names the text-only loads by the outer config; mlx-vlm flattens the
# nested text config, so the same family also arrives as the ``_text`` types.
GDN_MODEL_TYPES = frozenset(
    {
        "prism_hadamard_qwen35",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_next",
    }
)

GDN_FAMILY = StateFamilySpec(
    label="gdn",
    wrapper_cls=GDNPagedAttentionWrapper,
    is_state_module=is_linear_attention,
    mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    # Scheduler-side mamba caching strategies the GDN state path implements.
    supported_cache_modes=("none", "align"),
    layer_name="linear_attn",
)


def build_gdn_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
    *,
    tp_size: int = 1,
    local_layers: Sequence[Any] | None = None,
) -> HybridRuntimePlan:
    """Resolve topology and local state geometry without modifying global args."""
    gdn_config = GDNHybridConfig.from_model_args(model_args)
    if tp_size < 1 or (tp_size > 1 and local_layers is None):
        raise ValueError("GDN TP planning requires a positive size and local layers")
    if local_layers is not None:
        if len(local_layers) != num_layers:
            raise ValueError("GDN local layer count does not match num_layers")
        gdn_config = gdn_config.with_local_heads(local_layers, tp_size)
    return HybridRuntimePlan(
        layers=HybridLayerPlan(layer_roles=gdn_config.layer_roles(num_layers)),
        family=GDN_FAMILY,
        geometry=gdn_config.state_geometry(),
        state_dtypes=state_dtypes,
    )
