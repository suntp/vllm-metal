# SPDX-License-Identifier: Apache-2.0
"""Tensor sharding of the mlx-vlm Qwen4 MoE language backbone."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mlx.core as mx
from mlx.nn.layers.distributed import shard_inplace, shard_linear
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpGatedDeltaNet,
    Qwen4ExpModel,
    Qwen4ExpSparseMoeBlock,
)

from vllm_metal.attention.runtime.families.qwen4 import Qwen4TPLayout, qwen4_layer_plan
from vllm_metal.distributed.models import validate_tp_binding, validate_tp_quantization

if TYPE_CHECKING:
    from mlx_vlm.models.qwen4_exp.config import TextConfig

    from vllm_metal.attention.runtime.families.gdn import GDNHybridConfig
    from vllm_metal.distributed.tensor_parallel import TensorParallelGroup


class _TensorParallelMoE(Qwen4ExpSparseMoeBlock):
    """Reduce the combined expert branch before the decoder's HC injection."""

    def __call__(self, x: mx.array) -> mx.array:
        return mx.distributed.all_sum(super().__call__(x), group=self.sharding_group)


def _check_projection(module: Any, name: str, shape: tuple[int, ...]) -> None:
    """Compare logical matrix dimensions without evaluating packed weights."""
    if getattr(module, "bias", None) is not None:
        raise NotImplementedError(f"Qwen4 TP requires a bias-free {name}")
    if hasattr(module, "scales"):
        width = shape[-1]
        if (
            width % module.group_size
            or module.scales.shape != (*shape[:-1], width // module.group_size)
            or getattr(module, "biases", None) is None
            or module.biases.shape != module.scales.shape
            or width * module.bits % 32
        ):
            raise ValueError(f"Invalid affine groups for {name}")
        shape = (*shape[:-1], width * module.bits // 32)
    if module.weight.shape != shape:
        raise ValueError(
            f"Unexpected {name} shape {module.weight.shape}, expected {shape}"
        )


def _check_moe(mlp: Qwen4ExpSparseMoeBlock, args: TextConfig, size: int) -> None:
    if type(mlp) is not Qwen4ExpSparseMoeBlock:
        raise NotImplementedError("Qwen4 TP requires native unwrapped MoE blocks")
    if not 0 < mlp.top_k <= mlp.num_experts or (mlp.num_experts, mlp.top_k) != (
        args.num_experts,
        args.num_experts_per_tok,
    ):
        raise ValueError("Qwen4 router and expert counts disagree")
    hidden = args.hidden_size
    _check_projection(mlp.gate, "gate", (args.num_experts, hidden))
    _check_projection(mlp.shared_expert_gate, "shared_expert_gate", (1, hidden))
    for name, width, prefix in (
        ("switch_mlp", args.moe_intermediate_size, (args.num_experts,)),
        ("shared_expert", args.shared_expert_intermediate_size, ()),
    ):
        if width <= 0 or width % size:
            raise ValueError(f"Cannot split {name} width {width} at TP={size}")
        expert = getattr(mlp, name)
        _check_projection(
            expert.gate_proj, f"{name}.gate_proj", (*prefix, width, hidden)
        )
        _check_projection(expert.up_proj, f"{name}.up_proj", (*prefix, width, hidden))
        _check_projection(
            expert.down_proj, f"{name}.down_proj", (*prefix, hidden, width)
        )


def _shard_moe(mlp: Qwen4ExpSparseMoeBlock, tp: TensorParallelGroup) -> None:
    for expert in (mlp.switch_mlp, mlp.shared_expert):
        shard_inplace(expert.gate_proj, "all-to-sharded", group=tp.group)
        shard_inplace(expert.up_proj, "all-to-sharded", group=tp.group)
        shard_inplace(expert.down_proj, "sharded-to-all", group=tp.group)
    # Preserve parameter paths and reuse the provider's routing and gate math.
    mlp.__class__ = _TensorParallelMoE
    mlp.sharding_group = tp.group


def _check_gdn(attn: Qwen4ExpGatedDeltaNet, hidden: int) -> None:
    if type(attn) is not Qwen4ExpGatedDeltaNet:
        raise NotImplementedError("Qwen4 TP requires native unwrapped GDN blocks")
    if (
        attn.key_dim != attn.num_k_heads * attn.head_k_dim
        or attn.value_dim != attn.num_v_heads * attn.head_v_dim
        or attn.num_v_heads % attn.num_k_heads
        or attn.conv1d.groups != attn.conv_dim
        or attn.conv1d.weight.shape != (attn.conv_dim, attn.conv_kernel_size, 1)
        or getattr(attn.conv1d, "bias", None) is not None
        or attn.dt_bias.shape != (attn.num_v_heads,)
        or attn.A_log.shape != (attn.num_v_heads,)
    ):
        raise ValueError("Invalid Qwen4 GDN convolution or recurrent layout")
    for name, rows in (
        ("in_proj_qkv", attn.conv_dim),
        ("in_proj_z", attn.value_dim),
        ("in_proj_b", attn.num_v_heads),
        ("in_proj_a", attn.num_v_heads),
    ):
        _check_projection(getattr(attn, name), name, (rows, hidden))
    _check_projection(attn.out_proj, "out_proj", (hidden, attn.value_dim))


def _shard_gdn(
    attn: Qwen4ExpGatedDeltaNet, tp: TensorParallelGroup, local: GDNHybridConfig
) -> None:
    # Q, K, and V have independent head ranges in both packed projections.
    cuts = [attn.key_dim, 2 * attn.key_dim]
    shard_inplace(attn.conv1d, lambda _path, _weight: (0, cuts), group=tp.group)
    shard_inplace(attn.in_proj_qkv, "all-to-sharded", segments=cuts, group=tp.group)
    for projection in (attn.in_proj_z, attn.in_proj_b, attn.in_proj_a):
        shard_inplace(projection, "all-to-sharded", group=tp.group)
    attn.dt_bias = mx.contiguous(mx.split(attn.dt_bias, tp.size)[tp.rank])
    attn.A_log = mx.contiguous(mx.split(attn.A_log, tp.size)[tp.rank])
    # Both native and paged GDN call out_proj. Let it own the only reduction
    # and leave the paged wrapper's mlx-lm sharding_group unset.
    attn.out_proj = shard_linear(attn.out_proj, "sharded-to-all", group=tp.group)
    attn.num_k_heads = local.num_key_heads
    attn.num_v_heads = local.num_value_heads
    attn.key_dim = local.num_key_heads * local.key_head_dim
    attn.value_dim = local.num_value_heads * local.value_head_dim
    attn.conv1d.groups = attn.conv_dim = local.state_geometry().conv_dim


def shard_qwen4_layers(body: Qwen4ExpModel, tp: TensorParallelGroup) -> None:
    """Validate every layer before mutating the first lazy projection."""
    validate_tp_binding(body, tp)
    if tp.size != 2 or body.args.model_type != "qwen4_moe_text":
        raise NotImplementedError("Qwen4 MoE sharding requires a TP2 text backbone")
    if not body.layers or len(body.layers) != body.args.num_hidden_layers:
        raise ValueError("Qwen4 layer count does not match the configuration")
    args = vars(body.args)
    plan = qwen4_layer_plan(args, len(body.layers))
    Qwen4TPLayout.from_model_args(args, 1).validate_layers(body.layers, plan)
    local = Qwen4TPLayout.from_model_args(args, tp.size)
    validate_tp_quantization(body, tp.size)
    for layer in body.layers:
        _check_moe(layer.mlp, body.args, tp.size)
        if layer.is_linear:
            _check_gdn(layer.linear_attn, body.args.hidden_size)
    for layer in body.layers:
        _shard_moe(layer.mlp, tp)
        if layer.is_linear:
            _shard_gdn(layer.linear_attn, tp, local.gdn)
    local.gdn.validate_layers(body.layers, plan.layer_roles)
