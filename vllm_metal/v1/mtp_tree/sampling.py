# SPDX-License-Identifier: Apache-2.0
"""Recursive rejection without replacement on each reachable tree row."""

import mlx.core as mx

from vllm_metal.v1.compact_nucleus import (
    draw_nucleus,
    supports_compact_topk,
)


def supports_block_draw(params, vocab):
    return all(
        0 < sp.temperature
        and not sp.min_p
        and 0 < sp.top_p < 1
        and supports_compact_topk(vocab, sp.top_k)
        for sp in params
    )


def draw(tree, raw, params, vocab, next_key, reqs):
    """Use independent request streams for seeded block verification."""
    if not supports_block_draw(params, vocab):
        return None
    proposal = getattr(tree, "proposal", None)
    block = getattr(tree, "block_verification", False)
    local = any(sp.seed is not None for sp in params)
    if local and (
        proposal is None or not block or any(sp.seed is None for sp in params)
    ):
        return None
    scaled = (
        raw[:, :vocab].astype(mx.float32)
        / mx.array([sp.temperature for sp in params], mx.float32)[:, None]
    )
    ranks = [sp.top_k for sp in params]
    nucleus = [sp.top_p for sp in params]
    rows = len(params)
    if local:
        from vllm_metal.v1.sampling_batch import native_sampling_key

        # A speculative round starts at the number of committed outputs.
        # Siblings at the same depth need distinct local counters.
        keys = (
            mx.stack(
                [
                    native_sampling_key(
                        state.sampling_params.seed,
                        state.generated_tokens,
                        domain="mtp_verify",
                    )
                    for _, state in reqs
                ]
            )
            .view(mx.int64)
            .reshape(-1)
        )
        seeds = keys[mx.array(tree.owners, mx.int32)]
    else:
        seeds = mx.broadcast_to(next_key().view(mx.int64).reshape(1), (rows,))
    if proposal is None:
        return draw_nucleus(
            scaled, nucleus, seeds, mx.arange(rows, dtype=mx.int32), ranks=ranks
        )[2]
    ids, q, mapping = proposal
    offsets = mx.array([tree.starts[r] for r in tree.owners], mx.int32)
    ends = mx.array([tree.starts[r + 1] for r in tree.owners], mx.int32)
    # Each parent owns its 16 distinct conditional logits. The last
    # possible leaf has no children and its dummy row is never tested.
    indices = mx.array(
        [
            mapping[r] * ids.shape[1] + min(i, ids.shape[1] - 1)
            for r, n in enumerate(tree.widths)
            for i in range(n)
        ],
        mx.int32,
    )
    tree_inputs = (
        ids.reshape(-1, 16)[indices],
        q.reshape(-1, 16)[indices],
        mx.array(tree.input_tokens, mx.int32),
        getattr(tree, "proposal_parents", tree.contract[0]),
        offsets,
        ends,
    )
    if block:
        from .block import sample

        return sample(
            scaled,
            nucleus,
            seeds,
            tree_inputs,
            ranks,
            tree.bounds,
            tree.max_rows,
            local=local,
        )[2]
    return draw_nucleus(scaled, nucleus, seeds, tree=tree_inputs, ranks=ranks)[2]
