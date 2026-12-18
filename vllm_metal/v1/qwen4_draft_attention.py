# SPDX-License-Identifier: Apache-2.0
"""Use the physical KV stride for indexed attention in the embedded draft head."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention
from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpAttention
from mlx_vlm.models.qwen4_exp.qsa_kernel import (
    QSAExecutionPlan,
    dispatch_qsa_attention,
    select_qsa_execution_plan,
)


@dataclass(slots=True)
class DraftBatch:
    """Ragged append spans in request order. History remains in its owning cache."""

    spans: list[tuple[QSAKVCache, int]]


class DraftAttention(Qwen4ExpAttention):
    """Keep MLX-VLM selection, projections and sparse reduction unchanged."""

    def __call__(
        self, x, mask=None, cache=None, position_ids=None, position_embeddings=None
    ):
        if isinstance(cache, DraftBatch):
            return self._packed(x, cache, position_ids)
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
        output = self._sparse(q, k, v, selection, cache, mask)
        out = output.transpose(0, 2, 1, 3).reshape(gate.shape)
        return self.o_proj(out * mx.sigmoid(gate))

    def _append_index(self, index, cache, positions):
        # At most top-k complete groups: every historical token is visible.
        # Save the raw keys and positions, and let MLX-VLM lazily pool missing
        # groups on the first sparse step. The target verifier is unchanged.
        selector = self.indexer
        length = index.shape[1]
        if (
            index.dtype == mx.bfloat16
            and selector.kv_heads == 1
            and (cache.offset + length) // selector.compress_ratio
            <= selector.block_topk
        ):
            cache.update_indexer(index[:, :, -selector.head_dim :], positions)
            return None
        return selector.select_from_projected(index, cache, positions)

    def _packed(self, x, batch, positions):
        # Project and rotate every new KV row together. Split before indexing
        # or attending: no padding, no cross-request attention or history copy.
        index = self.indexer.index_qk_proj(x)
        q, k, v, gate, _ = self._prepare_projected_qkv(
            self.q_proj(x), self.k_proj(x), self.v_proj(x), None, positions, None, None
        )
        parts = []
        start = 0
        for cache, length in batch.spans:
            span = slice(start, start + length)
            start += length
            selection = self._append_index(index[:, span], cache, positions[:, span])
            keys, values = cache.update_and_fetch(k[:, :, span], v[:, :, span])
            queries = q[:, :, span]
            if selection is None:
                result = mx.fast.scaled_dot_product_attention(
                    queries, keys, values, scale=self.scale, mask="causal"
                )
            else:
                result = self._sparse(queries, keys, values, selection, cache, None)
            parts.append(result)
        out = mx.concatenate(parts, axis=2).transpose(0, 2, 1, 3).reshape(gate.shape)
        return self.o_proj(out * mx.sigmoid(gate))

    def _sparse(self, q, k, v, selection, cache, mask):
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
        return dispatch_qsa_attention(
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


def install_draft_attention(head) -> None:
    """Specialize the loaded draft layer without modifying the target or MLX-VLM."""
    for layer in head.layers:
        if type(layer.self_attn) is Qwen4ExpAttention:
            layer.self_attn.__class__ = DraftAttention
