# SPDX-License-Identifier: Apache-2.0
"""Use mlx-vlm's row-invariant Qwen4 decode math with scheduler-owned caches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward
from mlx_vlm.speculative.ops.linear import _target_verify_linear

from vllm_metal.attention.context import get_context
from vllm_metal.compiled_mlp import CompiledMLPBlock


def _apply_to_decode_rows(
    exact: Callable[[mx.array], mx.array],
    eager: Callable[[mx.array], mx.array],
    x: mx.array,
) -> mx.array:
    ctx = get_context()
    decode_rows = ctx.num_decode_tokens if ctx is not None else 0
    if decode_rows == 0:
        return eager(x)
    if x.shape[1] <= decode_rows:
        return exact(x)
    return mx.concatenate(
        (exact(x[:, :decode_rows]), eager(x[:, decode_rows:])), axis=1
    )


def qwen4_decode_linear(linear: Any, x: mx.array) -> mx.array:
    return _apply_to_decode_rows(
        lambda rows: _target_verify_linear(linear, rows), linear, x
    )


class Qwen4PagedDecode(Qwen4ExpBatchInvariantForward):
    """Keep the native hyper-connection and MoE math, with Metal's operators."""

    def _linear(self, linear, x):
        return qwen4_decode_linear(linear, x)

    def _linears(self, linears, x):
        return tuple(self._linear(linear, x) for linear in linears)

    def _feed_forward(self, block, x):
        exact = super()._feed_forward
        inner = block.inner if isinstance(block, CompiledMLPBlock) else block
        return _apply_to_decode_rows(lambda rows: exact(inner, rows), block, x)

    def _gated_delta(self, layer, inputs, mask, cache):
        return layer(inputs, mask=mask, cache=cache)

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        return attention(
            hidden_states, cache=cache, position_ids=position_ids, mask=mask
        )

    def _ple(self, module, hidden_states, input_ids, cache, mask):
        return module(hidden_states, input_ids, cache, mask)

    def ple_decode(self, module, hidden_states, input_ids, cache, mask):
        return super()._ple(module, hidden_states, input_ids, cache, mask)

    def backbone_hidden(self, model, inputs, cache):
        pre_mixer = self._model(model, inputs, cache, None, None)
        return self._hyper_connection(
            model.hyper_connection_mixer, pre_mixer
        ), pre_mixer

    def project(self, language_model, mixed, logits_indices):
        if logits_indices is not None:
            mixed = mx.take(mixed, logits_indices, axis=1)
        if language_model.args.tie_word_embeddings:
            embedding = language_model.model.embed_tokens
            return _apply_to_decode_rows(
                lambda rows: self._embedding_as_linear(embedding, rows),
                embedding.as_linear,
                mixed,
            )
        return self._linear(language_model.lm_head, mixed)


QWEN4_PAGED_DECODE = Qwen4PagedDecode()
