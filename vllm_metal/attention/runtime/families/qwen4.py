# SPDX-License-Identifier: Apache-2.0
"""Qwen4 topology with separate GDN and PLE state modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from vllm_metal.attention.caches.qsa import QSAIndexerConfig
from vllm_metal.attention.impls.ple import PLEPagedWrapper, is_qwen4_ple
from vllm_metal.attention.runtime.families.gdn import GDN_FAMILY, GDNHybridConfig
from vllm_metal.attention.runtime.hybrid_plan import (
    ATTENTION_LAYER,
    STATE_LAYER,
    ConvStateGeometry,
    HybridLayerPlan,
    HybridRuntimePlan,
    StateComponentPlan,
    StateFamilySpec,
)

QWEN4_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
_QSA_LAYER_TYPES = frozenset(
    {"full_attention", "indexed_attention", "qwen_sparse_attention"}
)

_PLE_FAMILY = StateFamilySpec(
    label="qwen4_ple",
    wrapper_cls=PLEPagedWrapper,
    is_state_module=is_qwen4_ple,
    mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    supported_cache_modes=("none", "align"),
    layer_name="ple",
)


def build_qwen4_hybrid_plan(
    model_args: Mapping[str, Any],
    num_layers: int,
    state_dtypes: tuple[torch.dtype, ...],
) -> HybridRuntimePlan:
    layer_types = model_args["layer_types"]
    if len(layer_types) != num_layers:
        raise ValueError("Qwen4 requires one layer type per decoder layer")
    if set(layer_types) - _QSA_LAYER_TYPES - {"linear_attention"}:
        raise ValueError(f"Unsupported Qwen4 layer types: {layer_types!r}")
    layers = HybridLayerPlan(
        tuple(
            STATE_LAYER if kind == "linear_attention" else ATTENTION_LAYER
            for kind in layer_types
        )
    )
    if not layers.num_state or not layers.num_attention:
        raise ValueError("Qwen4 MoE requires both GDN and QSA layers")

    # The checkpoint names PLE layers with one-based indices.
    ple_indices = tuple(int(i) - 1 for i in model_args.get("ple_layer_ids", ()))
    auxiliary_states: tuple[StateComponentPlan, ...] = ()
    ngram_context_len = 0
    if ple_indices:
        if len(set(ple_indices)) != len(ple_indices) or not set(ple_indices).issubset(
            layers.state_indices
        ):
            raise ValueError("Qwen4 PLE requires distinct GDN layers")
        ngram_size = int(model_args["ngram_size"])
        kernel_size = int(model_args["ple_conv_kernel_size"])
        if ngram_size < 2 or kernel_size < 2:
            raise ValueError(
                "Qwen4 PLE requires a causal n-gram and convolution window"
            )
        auxiliary_states = (
            StateComponentPlan(
                family=_PLE_FAMILY,
                geometry=ConvStateGeometry(
                    conv_kernel_dim=(kernel_size - 1) * ngram_size + 1,
                    conv_dim=int(model_args["hc_count"])
                    * int(model_args["hidden_size"]),
                ),
                # vLLM uses mamba_cache_dtype for both convolution states.
                state_dtypes=state_dtypes[:1],
                layer_indices=ple_indices,
            ),
        )
        ngram_context_len = ngram_size - 1

    return HybridRuntimePlan(
        layers=layers,
        family=GDN_FAMILY,
        geometry=GDNHybridConfig.from_model_args(model_args).state_geometry(),
        state_dtypes=state_dtypes,
        auxiliary_states=auxiliary_states,
        ngram_context_len=ngram_context_len,
        qsa_indexer=QSAIndexerConfig(
            head_dim=int(model_args["indexer_head_dim"]),
            compress_ratio=int(model_args["indexer_compress_ratio"]),
        ),
    )
