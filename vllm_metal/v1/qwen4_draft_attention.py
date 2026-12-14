# SPDX-License-Identifier: Apache-2.0
"""Use the physical KV stride for indexed attention in the embedded draft head."""

from __future__ import annotations

import mlx.core as mx
from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention
from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention
from mlx_vlm.models.qwen4_exp.qsa_kernel import (
    QSAExecutionPlan,
    dispatch_qsa_attention,
    select_qsa_execution_plan,
)


class DraftAttention(Qwen4ExpAttention):
    """Keep MLX-VLM selection, projections and sparse reduction unchanged."""

    def __call__(
        self, x, mask=None, cache=None, position_ids=None, position_embeddings=None
    ):
        if (
            type(cache) is not QSAKVCache
            or not isinstance(mask, str)
            or mask != "causal"
            or getattr(cache, "left_padding", None) is not None
        ):
            return super().__call__(x, mask, cache, position_ids, position_embeddings)

        selection = self.indexer.select(x, cache, position_ids)
        if selection is None:
            # The index was appended already. Use the same dense path as MLX-VLM.
            return Qwen3_5Attention.__call__(
                self, x, mask, cache, position_ids, position_embeddings
            )
        q, k, v, gate, mask = self._prepare_projected_qkv(
            self.q_proj(x),
            self.k_proj(x),
            self.v_proj(x),
            cache,
            position_ids,
            position_embeddings,
            None,
        )
        blocks, ends = selection.selected_blocks, selection.query_ends
        ratio = self.indexer.compress_ratio
        plan = select_qsa_execution_plan(
            q, k, v, blocks, ends, block_size=ratio, causal=True
        )
        if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
            # Both selected groups and the partial tail are bounded by query_ends.
            # The physical length only supplies the head stride. Slicing here would
            # force mx.contiguous to copy all previous tokens on every append.
            k, v = cache.keys, cache.values
        output = dispatch_qsa_attention(
            q,
            k,
            v,
            blocks,
            ends,
            cache=cache,
            scale=self.scale,
            block_size=ratio,
            causal=True,
            mask=mask,
            mask_factory=lambda: self.indexer.build_mask(selection),
        )
        out = output.transpose(0, 2, 1, 3).reshape(gate.shape)
        return self.o_proj(out * mx.sigmoid(gate))


def install_draft_attention(head) -> None:
    """Specialize the loaded draft layer without modifying the target or MLX-VLM."""
    for layer in head.layers:
        if type(layer.self_attn) is Qwen4ExpAttention:
            layer.self_attn.__class__ = DraftAttention
