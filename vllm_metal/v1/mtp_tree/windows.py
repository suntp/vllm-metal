# SPDX-License-Identifier: Apache-2.0
"""Trace the recurrent prefix and publish only its accepted state."""

from dataclasses import dataclass, field

import mlx.core as mx

from .scan import TreeTape, selected_conv


@dataclass
class Capture:
    width: int
    outputs: list = field(default_factory=list)
    ple_inputs: tuple | None = None
    ple_rows: mx.array | None = None


def _unique(values):
    slots = {}
    roots = []
    pattern = []
    for a in values:
        i = slots.setdefault(id(a), len(roots))
        if i == len(roots):
            roots.append(a)
        pattern.append(i)
    return roots, tuple(pattern)


def _commit_recurrent(tree, states, updates):
    lanes = list(range(len(tree.trees)))
    paths = tree.convolution(3)

    def commit(order, final):
        off = 0
        for state, layer, conv, old in states:
            mixed, k, g, d = updates[off : off + 4]
            off += 4
            if old.prior is None:
                root, prior = old.first, old
            else:
                root, prior = updates[off], None
                off += 1
            state.set_pending_conv_state(
                layer, lanes, selected_conv(mixed, conv, paths, final)
            )
            tape = TreeTape(root, tree.bounds, k, g, d, tree.chosen, prior)
            state.set_pending_recurrent_state(layer, lanes, tape.resolve(), replay=tape)
        assert off == len(updates)

    tree.commits.append(commit)


def trace_prefix(ctx, layers, inputs, capture):
    """Run the ordinary prefix without publishing its provisional state."""
    tree = ctx.draft_tree
    incoming = ctx.qwen4_mixed_hc_transition
    start = len(tree.commits)
    previous = tree.capture
    tree.capture = capture
    x, ids, mask, cache, pos = inputs
    exposed = []
    try:
        for layer in layers:
            x = layer._forward(ctx, x, ids, mask, cache, pos)
            exposed.append(x)
        transition = ctx.qwen4_mixed_hc_transition
        if layers[-1]._next_mixed_hc is None:
            assert transition is None
            tail = ()
        elif (
            transition is not None
            and transition[1] is x
            and all(a is not None for a in transition[2:])
        ):
            tail = transition[2:]
        else:
            return None
        assert len(tree.commits) == start + len(layers) + int(
            capture.ple_rows is not None
        )
        return [*exposed, *tail, *capture.outputs]
    finally:
        tree.capture = previous
        del tree.commits[start:]
        ctx.qwen4_mixed_hc_transition = incoming
        ctx.qwen4_expert_transition = None
