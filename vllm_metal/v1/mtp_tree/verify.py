# SPDX-License-Identifier: Apache-2.0
"""Packed verification of a forest of independent Qwen4 draft trees."""

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.v1.sampling_batch import SamplingBatch

from .layout import branch_indices, walk
from .tree import DraftTree


def tree_hashes(wrapper, tokens, history, xp, rows, owners, paths):
    """Hash only ancestors of each branch, including pre-binding PLE lookups."""
    n = wrapper._inner.ple_embedding.context_len
    contexts = [
        (list(history[r]) + [rows[j] for j in path[:-1]])[-n:]
        for r, path in zip(owners, paths, strict=True)
    ]
    return wrapper._hash_ids(
        tokens, contexts, list(range(len(rows) + 1)), xp=xp, varlen=False
    )


class TreeBatch:
    """Request-major anchors, draft nodes and ancestor paths."""

    def __init__(self, segments, reqs, *, branched=True, parents=(), trees=None):
        self.parents = parents
        self.branched = branched
        self.scores = None
        self.history = {}
        self.dynamic = trees is not None
        self.greedy = False
        self.linear_copy = False
        self.capture = None
        self.prefix = self.prefix_result = self.prefix_tail = None
        self.trees = trees or [
            DraftTree(
                tuple(s.draft_token_ids),
                (0, 1, parents[i])
                if branched
                else tuple(range(len(s.draft_token_ids))),
            )
            for i, s in enumerate(segments)
        ]
        self.segments = segments
        self.adaptive = False
        self.widths = [len(t.tokens) + 1 for t in self.trees]
        self.max_rows = max(self.widths)
        from itertools import accumulate

        self.starts = list(accumulate(self.widths, initial=0))
        self.owners = [r for r, w in enumerate(self.widths) for _ in range(w)]
        self.paths = [
            [self.starts[r] + j for j in path]
            for r, t in enumerate(self.trees)
            for path in t.paths
        ]
        self.input_tokens = [t for seg in segments for t in seg.input_token_ids]
        self.bounds = mx.array(self.starts, mx.int32)
        self.commits = []
        self.qsa_addresses = {}
        self.owner_ids = None
        self.closed_rows = None
        self.multiblock = False
        if self.dynamic:
            from .layout import forest_indices

            self.ancestors = mx.array(
                [
                    sum(1 << (j - self.starts[r]) for j in path)
                    for r, path in zip(self.owners, self.paths, strict=True)
                ],
                mx.int32,
            )
            self.meta, self.windows, self.closings, self.blocks = forest_indices(self)
            self.multiblock = True
            self.slot_ids = {}
            self.pages = {}
        elif branched:
            self.ancestors = mx.array(
                [mask for p in parents for mask in (1, 3, 7, 9 | (p << 1))], mx.int32
            )
            self.meta, self.windows = branch_indices(
                self.ancestors, [s.cache_start_pos for s in segments]
            )
            self.slot_ids = {}
            self.pages = {}
        parents = mx.array(
            [p for tree in self.trees for p in (-1, *tree.parents)], mx.int32
        )
        stops = []
        limits = []
        for _, r in reqs:
            params = r.sampling_params
            limit = params.max_tokens
            limits.append(
                self.max_rows
                if limit is None
                else max(1, min(self.max_rows, limit - r.generated_tokens))
            )
            stops.append(
                [
                    params.eos_token_id if params.eos_token_id is not None else -1,
                    *(params.stop_token_ids or []),
                ]
            )
        n = max(map(len, stops))
        stops = mx.array([s + [-1] * (n - len(s)) for s in stops], mx.int32)
        self.contract = (parents, mx.array(limits, mx.int32), stops)

    def convolution(self, width):
        if width not in self.windows:
            base = len(self.trees) * width
            self.windows[width] = mx.array(
                [
                    (
                        list(range(r * width, r * width + width))
                        + [base + j for j in path]
                    )[-width - 1 :]
                    for r, path in zip(self.owners, self.paths, strict=True)
                ],
                mx.int32,
            )
        return self.windows[width]

    def submit(self, logits, reqs, vocab, next_key):
        self.vocab_size = vocab
        parents, limits, stops = self.contract
        # Sample the target distribution at every node. Follow only
        # matching children, including lookup-only edges after correction.
        params = [reqs[r][1].sampling_params for r in self.owners]
        lengths = [
            reqs[r][1].generated_tokens + len(path) - 1
            for r, path in zip(self.owners, self.paths, strict=True)
        ]
        from .sampling import draw

        decisions = (
            mx.argmax(logits[0, :, :vocab], axis=-1).astype(mx.int32)
            if self.greedy
            else draw(self, logits[0], params, vocab, next_key, reqs)
        )
        if decisions is None:
            decisions = SamplingBatch.native_sample(
                logits[0],
                params,
                vocab_size=vocab,
                next_native_rng_key=next_key,
                output_lengths=lengths,
                # A joining lane may have no proposal probabilities. Draw
                # from the target at each path depth using its request key.
                allow_seed=True,
            ).token_ids.astype(mx.int32)
        rows, final, fresh = walk(
            decisions,
            self.bounds,
            parents,
            mx.array(self.input_tokens, mx.int32),
            self.max_rows,
            limits,
            stops,
        )
        # Transfer calibration bins with the existing decision, without
        # a second synchronization or a vocabulary-sized copy.
        self.result = (
            mx.concatenate([fresh, (self.scores * 8).astype(mx.int32)], axis=1)
            if self.scores is not None
            else fresh
        )
        if self.branched:
            self.chosen = self.ancestors[final]
        self.rows = rows
        for write in self.commits:
            write(rows, final)
        self.commits.clear()
        return self.result

    def accepted(self):
        emitted = []
        self.bins = []
        for row, _tree in zip(self.result.tolist(), self.trees, strict=True):
            self.bins.append(min(7, row[-1]) if self.scores is not None else 0)
            n = row[0]
            if not 1 <= n <= max(map(len, _tree.paths)):
                raise RuntimeError("Invalid or inconsistent MTP accepted path")
            tokens = row[1 : 1 + n]
            if any(t < 0 or t >= self.vocab_size for t in tokens):
                raise RuntimeError("MTP verification returned an invalid token")
            emitted.append(tokens)

        return emitted

    def gdn(self, wrapper, x, ctx):
        from vllm_metal.v1.mtp_tree.scan import (
            TreeTape,
            prepare_inputs,
            scan,
            selected_conv,
        )

        state = wrapper._gdn_state_cache
        layer = wrapper._gdn_cache_idx
        step = wrapper._prepare_gdn_forward_state(x, ctx)
        key = tuple(step.slot_ids)
        if key not in self.slot_ids:
            self.slot_ids[key] = mx.array(key, mx.int32)
        ids = self.slot_ids[key]
        slots = None
        previous = None
        if wrapper._gdn_storage.compact_input is not None:
            conv = state.conv_states[layer]
            src = state.recurrent_states[layer]
            entry = state.input_replay.get(layer)
            if isinstance(entry, TreeTape):
                previous = entry
        else:
            conv = state.gather_conv_rows(layer, ids)
            state.apply_pending_recurrent_state(layer)
            src = state.recurrent_states[layer]
            slots = ids
        indices = self.convolution(conv.shape[1])
        mixed, z, q, k, v, g, beta = prepare_inputs(wrapper, step, conv, indices, ctx)
        width = self.max_rows
        if self.capture is not None:
            width = self.capture.width
        elif (
            self.adaptive and len(self.widths) > 1 and ctx.qwen4_matrix_plan is not None
        ):
            width = ctx.qwen4_matrix_plan.state_width(width)
        y, replay = scan(
            src,
            self.bounds,
            k,
            g,
            self.ancestors,
            q,
            v,
            beta,
            slots,
            width=width,
            previous=previous,
            linear=self.linear_copy and self.capture is None,
            retain=True,
        )

        if self.capture is not None:
            tape = replay(self.bounds)
            self.capture.outputs.extend((mixed, tape.k, tape.g, tape.delta))
            if tape.prior is None:
                self.capture.outputs.append(tape.first)

        def commit(paths, final):
            state.set_pending_conv_state(
                layer, step.slot_ids, selected_conv(mixed, conv, indices, final)
            )
            tape = replay(self.chosen)
            state.set_pending_recurrent_state(
                layer, step.slot_ids, tape.resolve(), replay=tape
            )

        self.commits.append(commit)
        return wrapper._project_output(y, z, step, fused_prework=True)

    def hashes(self, wrapper, tokens, history, xp):
        return tree_hashes(
            wrapper, tokens, history, xp, self.input_tokens, self.owners, self.paths
        )

    def ple(self, inner, normed, gated, conv, state, layer, ids):
        width = conv.shape[1]
        windows = mx.concatenate([conv.flatten(0, 1), normed[0]])[
            self.convolution(width)
        ]
        if self.capture is not None:
            self.capture.ple_rows = windows
        self.commits.append(
            lambda paths, final: state.write_conv_rows(layer, windows[final, 1:], ids)
        )
        return gated + nn.silu(inner.conv1d(windows)).transpose(1, 0, 2)

    def attention(self, wrapper, x, ctx):
        from . import attention

        pool = wrapper._layer_cache
        banks, slots = attention.bindings(self, ctx, pool)
        out, updates = attention.compute(
            wrapper._inner,
            x,
            *self.meta,
            banks,
            getattr(self, "closings", None),
            plan=ctx.qwen4_matrix_plan,
        )
        self.commits.append(
            lambda order, leaves: attention.publish(
                pool, slots, updates, order, leaves, self
            )
        )
        return out
