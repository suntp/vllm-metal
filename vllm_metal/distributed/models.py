# SPDX-License-Identifier: Apache-2.0
"""Native model contracts consumed by the MLX tensor-parallel runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    import mlx.core as mx
    import torch

    from vllm_metal.attention.runtime.hybrid_plan import HybridRuntimePlan
    from vllm_metal.distributed.tensor_parallel import TensorParallelGroup


def validate_tensor_parallel_model_type(
    model_type: str | None, *, provider: str
) -> None:
    """Check the qualified provider/families without importing MLX at startup."""
    if provider != "mlx-lm" or model_type not in (
        "qwen3",
        "qwen3_5",
        "qwen3_5_moe",
    ):
        raise NotImplementedError(
            "Metal TP supports mlx-lm Qwen3 and Qwen3.5 text models; "
            f"got provider={provider!r}, model_type={model_type!r}"
        )


def validate_tp_binding(model: Any, tp: TensorParallelGroup) -> None:
    """Require a matching bound group and an unsharded model."""
    if (
        tp.size < 1
        or not 0 <= tp.rank < tp.size
        or len(tp.ranks) != tp.size
        or len(set(tp.ranks)) != tp.size
        or (tp.group.rank(), tp.group.size()) != (tp.rank, tp.size)
    ):
        raise ValueError("Model sharding requires the bound vLLM TP identity")
    for _, module in model.named_modules():
        group = getattr(module, "group", None) or getattr(
            module, "sharding_group", None
        )
        if group is not None and group.size() > 1:
            raise ValueError("Model weights have already been tensor-parallel sharded")


def validate_tp_quantization(model: Any, tp_size: int) -> None:
    """Check packed row-parallel projections before slicing any weights."""
    import mlx.nn as nn

    for path, module in model.named_modules():
        if isinstance(module, nn.QQLinear):
            raise NotImplementedError(f"Metal TP does not support QQLinear: {path}")
        mode = getattr(module, "mode", None)
        if mode is not None and mode != "affine":
            raise NotImplementedError(
                f"Metal TP requires affine quantized modules; {path} uses mode={mode!r}"
            )
        if not path.endswith((".o_proj", ".out_proj", ".down_proj")):
            continue
        if not hasattr(module, "scales"):
            continue
        for name in ("weight", "scales", "biases"):
            parameter = getattr(module, name, None)
            if (
                parameter is None
                or not parameter.shape[-1]
                or parameter.shape[-1] % tp_size
            ):
                raise ValueError(
                    f"{path}.{name} packed input width must split evenly at TP={tp_size}"
                )
        weight, scales = module.weight.shape, module.scales.shape
        if (
            weight[:-1] != scales[:-1]
            or module.biases.shape != scales
            or weight[-1] * 32 != scales[-1] * module.group_size * module.bits
        ):
            raise ValueError(f"{path} packed weight and affine groups disagree")


class TensorParallelModelAdapter(Protocol):
    """One loaded model's native sharding, local layout and output contract."""

    model: Any
    tp: TensorParallelGroup

    @property
    def text_model(self) -> Any: ...

    @property
    def vocabulary_is_sharded(self) -> bool:
        """Whether projecting logits requires a collective across TP ranks."""
        ...

    def shard(self) -> None: ...

    def local_attention_dims(self) -> tuple[int, int, int]: ...

    def compute_logits(self, hidden_states: mx.array) -> mx.array: ...

    def build_hybrid_plan(
        self,
        model_args: Mapping[str, Any],
        num_layers: int,
        state_dtypes: tuple[torch.dtype, ...],
    ) -> HybridRuntimePlan: ...


class _QwenTensorParallelModelAdapter:
    """mlx-lm Qwen3's replicated head and native attention/MLP sharder."""

    def __init__(self, model: Any, tp: TensorParallelGroup) -> None:
        self.model = model
        self.tp = tp

    @property
    def text_model(self) -> Any:
        return self.model

    @property
    def vocabulary_is_sharded(self) -> bool:
        return False

    def _attention_layers(self) -> list[Any]:
        return [layer.self_attn for layer in self.model.layers]

    def _attention_dims(self, attention: Any) -> tuple[int, int, int]:
        args = self.text_model.args
        head_dim = args.head_dim or args.hidden_size // args.num_attention_heads
        return attention.n_heads, attention.n_kv_heads, head_dim

    def _require_divisible(self, name: str, value: int) -> None:
        if value <= 0 or value % self.tp.size:
            raise ValueError(
                f"TP={self.tp.size} requires {name}={value} to be positive "
                "and divisible by the TP size"
            )

    def _local_kv_heads(self) -> int:
        heads = self.text_model.args.num_key_value_heads
        self._require_divisible("num_key_value_heads", heads)
        return heads // self.tp.size

    def _validate_dimensions(self) -> None:
        args = self.text_model.args
        self._require_divisible("num_attention_heads", args.num_attention_heads)
        self._local_kv_heads()
        if args.num_attention_heads % args.num_key_value_heads:
            raise ValueError("num_attention_heads must divide into GQA groups")
        self._checked_attention_dims(args.num_attention_heads, args.num_key_value_heads)
        if self.vocabulary_is_sharded:
            self._require_divisible("vocab_size", args.vocab_size)
        names = (
            ("moe_intermediate_size", "shared_expert_intermediate_size")
            if getattr(args, "num_experts", 0)
            else ("intermediate_size",)
        )
        for name in names:
            self._require_divisible(name, getattr(args, name))

    def shard(self) -> None:
        """Validate before native parameter mutation; never evaluate full weights."""
        tp = self.tp
        validate_tp_binding(self.model, tp)
        if tp.size == 1:
            return
        self._validate_dimensions()
        validate_tp_quantization(self.model, tp.size)
        self.model.shard(group=tp.group)

    def _checked_attention_dims(
        self, q_heads: int, kv_heads: int
    ) -> tuple[int, int, int]:
        dims = {self._attention_dims(layer) for layer in self._attention_layers()}
        if len(dims) != 1:
            raise ValueError("Expected a uniform, nonempty SDPA layout")
        actual = dims.pop()
        args = self.text_model.args
        head_dim = args.head_dim or args.hidden_size // args.num_attention_heads
        if actual != (q_heads, kv_heads, head_dim):
            raise ValueError("SDPA geometry does not match the expected head layout")
        return actual

    def local_attention_dims(self) -> tuple[int, int, int]:
        return self._checked_attention_dims(
            self.text_model.args.num_attention_heads // self.tp.size,
            self._local_kv_heads(),
        )

    def compute_logits(self, hidden_states: mx.array) -> mx.array:
        """Preserve the native head's replicated or vocabulary-parallel layout."""
        text = self.text_model
        if text.args.tie_word_embeddings:
            return text.model.embed_tokens.as_linear(hidden_states)
        logits = text.lm_head(hidden_states)
        if self.vocabulary_is_sharded and self.tp.size > 1:
            from mlx_lm.models.base import gather_last_axis

            logits = gather_last_axis(logits, self.tp.group)
        return logits

    def build_hybrid_plan(
        self,
        model_args: Mapping[str, Any],
        num_layers: int,
        state_dtypes: tuple[torch.dtype, ...],
    ) -> HybridRuntimePlan:
        raise NotImplementedError("This TP model has no qualified local state plan")


class _Qwen35TensorParallelModelAdapter(_QwenTensorParallelModelAdapter):
    def _local_kv_heads(self) -> int:
        heads = self.text_model.args.num_key_value_heads
        # mlx-lm repeats whole Qwen3.5 KV heads when ranks outnumber them.
        if 0 < heads < self.tp.size and self.tp.size % heads == 0:
            return 1
        return super()._local_kv_heads()

    @property
    def text_model(self) -> Any:
        return self.model.language_model

    @property
    def vocabulary_is_sharded(self) -> bool:
        return not self.text_model.args.tie_word_embeddings

    def _attention_layers(self) -> list[Any]:
        return [layer.self_attn for layer in self.model.layers if not layer.is_linear]

    def _attention_dims(self, attention: Any) -> tuple[int, int, int]:
        return (
            attention.num_attention_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )

    def _validate_dimensions(self) -> None:
        super()._validate_dimensions()
        if any(layer.is_linear for layer in self.model.layers):
            for name in ("linear_num_key_heads", "linear_num_value_heads"):
                self._require_divisible(name, getattr(self.text_model.args, name))

    def build_hybrid_plan(
        self,
        model_args: Mapping[str, Any],
        num_layers: int,
        state_dtypes: tuple[torch.dtype, ...],
    ) -> HybridRuntimePlan:
        from vllm_metal.attention.runtime.families.gdn import build_gdn_hybrid_plan

        return build_gdn_hybrid_plan(
            model_args,
            num_layers,
            state_dtypes,
            tp_size=self.tp.size,
            local_layers=self.model.layers,
        )


def tensor_parallel_model_adapter(
    model: Any, tp: TensorParallelGroup, *, provider: str = "mlx-lm"
) -> TensorParallelModelAdapter:
    """Resolve the native provider at the model boundary, before sharding."""
    from mlx_lm.models.qwen3 import Model as Qwen3Model
    from mlx_lm.models.qwen3_5 import Model as Qwen35Model

    validate_tensor_parallel_model_type(
        getattr(model, "model_type", None), provider=provider
    )
    if isinstance(model, Qwen35Model):
        return _Qwen35TensorParallelModelAdapter(model, tp)
    if isinstance(model, Qwen3Model):
        return _QwenTensorParallelModelAdapter(model, tp)
    raise NotImplementedError(
        "Loaded model does not implement the qualified TP contract"
    )
