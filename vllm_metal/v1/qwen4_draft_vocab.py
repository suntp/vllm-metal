# SPDX-License-Identifier: Apache-2.0
"""A two-bit draft shortlist shared by the Qwen4 proposers."""

import mlx.core as mx


def draft_prefix(reqs) -> int:
    """Use all live requests' recent text. Always retain special tokens."""
    highest = max(
        (t for _, state in reqs for t in state.token_ids[-32:] if t < 248000),
        default=0,
    )
    return next((n for n in (95744, 148288) if highest < n), 248000)


def proposal_skip(prefix: int) -> tuple[int, int] | None:
    # The shared Qwen4 text head retains its original special-token suffix.
    return (prefix, 248000) if prefix < 248000 else None


def make_coarse(head):
    # oMLX's Qwen MTP candidate policy: a lower-bit proposal matrix,
    # then rescore the strongest candidates with the model's original head.
    pieces = []
    for start in range(0, head.weight.shape[0], 16384):
        region = slice(start, start + 16384)
        weight = mx.dequantize(
            head.weight[region],
            head.scales[region],
            head.biases[region],
            group_size=head.group_size,
            bits=head.bits,
            mode=head.mode,
        )
        quantized = mx.quantize(weight, group_size=128, bits=2)
        mx.eval(*quantized)
        pieces.append(quantized)
    packed = tuple(mx.concatenate(group) for group in zip(*pieces, strict=True))
    mx.eval(*packed)
    return packed


def project_coarse(hidden, bank):
    return mx.quantized_matmul(hidden, *bank, group_size=128, bits=2)


def coarse_candidates(
    head,
    hidden: mx.array,
    bank,
    *,
    skip: tuple[int, int] | None = None,
    candidates: int = 64,
    projector=project_coarse,
):
    """Rank locally, then score only the selected rows of the original head.

    A skipped vocabulary interval excludes tokens from the proposal only.
    Map indices back before gathering weights or looking up conditional edges.
    """
    from vllm_metal.attention.impls.affine_q6 import indexed_q6_scores
    from vllm_metal.v1.native_logprobs import _topk_token_ids

    def project(span):
        return projector(hidden, tuple(w[span] for w in bank))

    if skip is None:
        logits = project(slice(None))
    elif skip[1] == bank[0].shape[0]:
        # An ordinary prefix has no suffix to project or renumber.
        logits = project(slice(skip[0]))
    else:
        start, end = skip
        logits = mx.concatenate(
            [project(slice(start)), project(slice(end, None))], axis=-1
        )
    width = logits.shape[-1]
    ids = _topk_token_ids(
        logits.reshape(-1, width),
        min(candidates, width),
        shortlist=mx.metal.is_available() and mx.default_device() == mx.gpu,
    )
    if skip is not None and skip[1] < bank[0].shape[0]:
        start, end = skip
        ids = mx.where(ids < start, ids, ids + (end - start))
    scores = indexed_q6_scores(head, hidden, ids)
    if scores is None:
        scores = mx.quantized_matmul(
            hidden.reshape(-1, 1, hidden.shape[-1]),
            *(mx.take(w, ids, axis=0) for w in (head.weight, head.scales, head.biases)),
            group_size=head.group_size,
            bits=head.bits,
            mode=head.mode,
        )
    shape = (*hidden.shape[:-1], ids.shape[-1])
    return ids.reshape(shape), scores.reshape(shape)
