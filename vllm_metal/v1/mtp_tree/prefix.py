# SPDX-License-Identifier: Apache-2.0
"""Start a read-only DFlash2 target prefix during the scheduler handoff.

The first recurrent layer needs only device proposals. The next two
also need the host PLE lookup. Nothing writes to a cache before normal
target traversal, and the scheduler may still clip or drop a proposal.
"""

from dataclasses import dataclass
from functools import cache

import mlx.core as mx
import numpy as np

from vllm_metal.patches.aux_hidden_states import _CaptureLayer

from .scan import TreeTape
from .tree import DraftTree


@cache
def _frontier():
    # Parents precede their children. Negative indices address the old
    # convolution rows, ordered oldest to newest.
    return mx.fast.metal_kernel(
        name="dflash_recurrent_prefix",
        input_names=["nodes", "anchor"],
        output_names=["ids", "mask", "conv"],
        source="""
        int i = thread_position_in_grid.x;
        ids[i] = i ? nodes[(i-1)*4] : anchor[0];
        int cur = i;
        uint bits = 0;
        for (int j = History; j >= 0 || cur >= 0; --j) {
            if (j >= 0) conv[(History+1)*i+j] = cur+History;
            if (cur >= 0) bits |= 1u << cur;
            cur = cur > 0 ? nodes[(cur-1)*4+1] : cur-1;
        }
        mask[i] = int(bits);
        """,
    )


def layout(nodes, anchor):
    n = nodes.shape[1] + 1
    # The same three preceding inputs used by TreeBatch.gdn.
    return _frontier()(
        inputs=[nodes, mx.array([anchor], mx.int32)],
        template=[("History", 3)],
        grid=(n, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, n), (n,), (n, 4)],
        output_dtypes=[mx.int32] * 3,
    )


@dataclass(slots=True)
class Flight:
    request_id: str
    anchor: int
    states: list
    layout: tuple
    head_plan: object
    first: list
    history: list
    tree: DraftTree | None = None
    slot: tuple = ()
    backing: object = None
    tail_plan: object = None
    rest: list | None = None
    checked_input: mx.array | None = None

    def matches(self, tree):
        return (
            self.request_id == tree.segments[0].req_id
            and self.anchor == tree.input_tokens[0]
            and self.tree == tree.trees[0]
        )

    def same_states(self, states, head):
        pending = self.states[:1] if head else self.states[1:]
        return all(
            a[2] is b[2] and a[3] is b[3] for a, b in zip(states, pending, strict=True)
        )


def _states(layers, width, *, pending=False):
    states = []
    for block in layers:
        linear = block.linear_attn
        if isinstance(linear, _CaptureLayer):
            return None
        storage = linear._gdn_storage
        i = linear._gdn_cache_idx
        if pending:
            state = storage
            conv = storage.pending_conv_states[i]
            prior = storage.pending_replay.get(i)
        else:
            state = storage.compact_input
            if state is None:
                return None
            conv = state.conv_states[i]
            prior = state.input_replay.get(i)
        if (
            not isinstance(prior, TreeTape)
            or conv is None
            or conv.shape[:2] != (1, 3)
            or prior.k.shape[1] != width
            or (prior.prior is not None and prior.prior.k.shape[1] != width)
        ):
            return None
        states.append((state, i, conv, prior))
    return states


def _inputs(leaves, states):
    from .windows import _unique

    for _, _, past, prev in states:
        leaves.extend((past, *prev.inputs))
    args, pattern = _unique(leaves)
    return args, (pattern, tuple((v.shape, v.dtype) for v in args))


class RecurrentPrefix:
    def __init__(self, layers, depth, stats):
        self.layers = layers
        self.width = depth + 1
        self.ple = layers[1].ple
        self.stats = stats
        self.plans = {}
        self.unchecked = set()
        self.validation = {}
        self.disabled = False
        self.clear()

    @classmethod
    def create(cls, body, depth, stats):
        from vllm_metal.attention.caches.storage import CacheViews
        from vllm_metal.attention.impls.ple import PLEPagedWrapper
        from vllm_metal.attention.impls.qwen4_mixed_hc import _MixedHCDecoderLayer

        # Only a recurrent prefix without draft taps or attention writes
        # can run speculatively. The second layer consumes the PLE table.
        layers = body.layers[:3]
        if (
            len(layers) != 3
            or any(
                type(block) is not _MixedHCDecoderLayer
                or not block.is_linear
                or block.training
                for block in layers
            )
            or ["ple" in block for block in layers] != [False, True, False]
            or not isinstance(layers[1].ple, PLEPagedWrapper)
            or not layers[1].ple.prefetch_enabled
            or not isinstance(layers[1].ple._state_cache.conv_states, CacheViews)
            or layers[2]._next_mixed_hc is None
        ):
            return None
        return cls(layers, depth, stats)

    def clear(self):
        self.pending = None
        self.slot = None

    def _submit(self, leaves, states):
        args, key = _inputs(leaves, states)
        plan = self.plans.get(key)
        if plan is None or not plan.compatible(args):
            return None, None
        if (passed := self.validation.get(plan)) is not None:
            matched = bool(passed.item())
            del self.validation[plan]
            if not matched:
                # Both parts share layer boundaries. A failed comparison
                # invalidates the whole speculative path for this model.
                self.disabled = True
                self.validation.clear()
                self.plans.clear()
                self.unchecked.clear()
                self.stats["prefix_mismatch"] += 1
                return None, None
            self.stats["prefix_validated"] += 1
        out = list(plan(args))
        mx.async_eval(*out)
        return plan, out

    def start(self, rid, req, anchor, nodes):
        self.pending = None
        if self.disabled or not self.plans:
            return None
        states = _states(self.layers, self.width, pending=True)
        if not states:
            return
        ids, bits, indices = layout(nodes, anchor)
        common = (mx.array([0, self.width], mx.int32), bits, indices)
        plan, out = self._submit([ids, *common], states[:1])
        if out is None:
            return
        n = self.ple._inner.ple_embedding.context_len
        # The runner appends this step's tokens before resolving the receipt.
        self.pending = Flight(rid, anchor, states, common, plan, out, [])
        return req, n

    def resolve(self, drafts, receipt):
        from vllm_metal.metal import _tree_ops

        from .verify import tree_hashes

        p = self.pending
        if p is None or receipt is None:
            return
        req, n = receipt
        ids = req.token_ids
        tree = drafts.get(p.request_id)
        if (
            tree is None
            or len(tree.tokens) + 1 != self.width
            or not ids
            or ids[-1] != p.anchor
        ):
            self.pending = None
            return
        p.tree = tree
        if self.slot is None or self.slot[0] != p.request_id:
            return
        ple = self.ple
        state = ple._state_cache
        i = ple._cache_idx
        p.history = ids[-n - 1 : -1]
        p.slot = self.slot[1]
        # Slots may move before the scheduler binds this request. Read
        # through the current view and recheck both slot and backing.
        p.backing = state.conv_states.backing(i)
        if p.slot[0] >= min(p.backing.shape[0], state.conv_states.shape(i)[0]):
            return
        conv = state.gather_conv_rows(i, mx.array(p.slot, mx.int32)).astype(
            p.first[0].dtype
        )
        c = conv.shape[1]
        paths = tree.paths
        tokens = [p.anchor, *tree.tokens]
        # The optional extension may predate the tree walker.
        if hasattr(_tree_ops, "tree_indices"):
            params = ple._hash_params(np)
            hashes = np.empty(len(tokens) * params[1].size, dtype=np.int64)
            _tree_ops.tree_indices(
                tokens,
                tree.parents,
                p.history,
                ple._inner.ple_embedding.eos_token_id,
                *params,
                hashes,
            )
            hashes = hashes.reshape(1, len(tokens), -1)
        else:
            hashes = tree_hashes(
                ple,
                np.array([tokens], np.int64),
                [p.history],
                np,
                tokens,
                [0] * self.width,
                paths,
            )
        table = ple._inner.ple_embedding.ngram_embedding
        data = getattr(table, "tree_embeddings", table)(hashes).reshape(
            1, self.width, -1
        )
        windows = mx.array(
            [(list(range(c)) + [c + j for j in path])[-c - 1 :] for path in paths],
            mx.int32,
        )
        p.tail_plan, p.rest = self._submit(
            [p.first[0], *p.layout, data, conv, windows], p.states[1:]
        )

    def bind(self, tree):
        p = self.pending
        self.clear()
        if self.disabled or len(tree.trees) != 1 or tree.max_rows != self.width:
            return
        tree.prefix = self
        if p is not None and p.matches(tree):
            tree.prefix_result = p

    def ready(self, ctx):
        p = ctx.draft_tree.prefix_result
        pool = self.ple._state_cache
        i = self.ple._cache_idx
        return (
            p is not None
            and p.rest is not None
            and ctx.ngram_context == [p.history]
            and p.backing is pool.conv_states.backing(i)
            and p.slot == tuple(pool.step_slot_ids(ctx, i, 1))
        )

    def _check(self, ctx, inputs, blocks, states, head, plan, out):
        """Record both tape layouts, then compare the first hit to live computation."""
        from vllm_metal.metal import _tree_ops

        from .windows import Capture, trace_prefix

        tree = ctx.draft_tree
        capture = Capture(self.width)
        expected = trace_prefix(ctx, blocks, inputs, capture)
        if expected is None:
            return None
        leaves = [
            inputs[1] if head else inputs[0],
            tree.bounds,
            tree.ancestors,
            tree.convolution(3),
        ]
        if not head:
            data, conv = capture.ple_inputs
            leaves.extend([data, conv, tree.convolution(conv.shape[1])])
            expected.append(capture.ple_rows)
        args, key = _inputs(leaves, states)
        if key not in self.plans:
            try:
                if not head and hasattr(_tree_ops.Replay, "after_lookup"):
                    self.plans[key] = _tree_ops.Replay.after_lookup(expected, args)
                else:
                    self.plans[key] = _tree_ops.Replay(expected, args, True)
                self.unchecked.add(self.plans[key])
                tree.prefix_calibration = True
            except (ValueError, RuntimeError):
                self.plans[key] = None
        if plan is None:
            if self.plans[key] is not None:
                self.stats["prefix_recorded"] += 1
                return expected
            return None
        if self.plans[key] is not plan:
            return None

        # Use only the independent computation for this step. Compare
        # every output now, but let the next submission read the verdict.
        passed = mx.all(
            mx.stack(
                [
                    mx.array_equal(a.view(mx.uint8), b.view(mx.uint8))
                    for a, b in zip(expected, out, strict=True)
                ]
            )
        )
        mx.async_eval(passed)
        self.unchecked.remove(plan)
        self.validation[plan] = passed
        tree.prefix_calibration = True
        self.stats["prefix_compared"] += 1
        return expected

    def run(self, layer, ctx, x, ids, mask, cache, pos):
        from .windows import _commit_recurrent

        tree = ctx.draft_tree
        if layer is self.layers[2]:
            tree.prefix = None
            return tree.prefix_tail
        if layer is not self.layers[0] and layer is not self.layers[1]:
            return None
        if (
            ctx.prompt_checkpoints
            or ctx.qwen4_matrix_plan is None
            or ctx.qwen4_expert_transition is not None
            or ctx.qwen4_mixed_hc_transition is not None
            or not tree.dynamic
            or not ctx.qwen4_ple_tokens
            or ctx.qwen4_ple_tokens[0] is not ids
            or x.shape[1] != self.width
        ):
            return None
        head = layer is self.layers[0]
        blocks = self.layers[:1] if head else self.layers[1:]
        states = _states(blocks, self.width)
        if not states:
            return None
        p = tree.prefix_result
        if not head:
            pool = self.ple._state_cache
            index = self.ple._cache_idx
            slots = pool.step_slot_ids(ctx, index, 1)
            self.slot = tree.segments[0].req_id, tuple(slots)
            if not self.ready(ctx):
                p = None
            elif x is not p.first[0]:
                # A replay awaiting its first comparison may be checked
                # against the independently computed head in the same step.
                # Never forward its results before both comparisons succeed.
                if x is not p.checked_input or p.tail_plan not in self.unchecked:
                    p = None
        if p is not None and not p.same_states(states, head):
            p = None
        plan = None if p is None else (p.head_plan if head else p.tail_plan)
        out = None if p is None else (p.first if head else p.rest)
        if plan is None or plan in self.unchecked:
            out = self._check(
                ctx, (x, ids, mask, cache, pos), blocks, states, head, plan, out
            )
            if out is None:
                return None
            if head and p is not None:
                p.checked_input = out[0]
        else:
            self.stats["prefix_first" if head else "prefix_tail"] += 1
        if head:
            _commit_recurrent(tree, states, out[1:])
        else:
            ctx.qwen4_mixed_hc_transition = (blocks[-1]._next_mixed_hc, *out[1:5])
            tree.prefix_tail = out[1]
            slot_ids = mx.array(slots, mx.int32)
            tree.commits.append(
                lambda rows, final: pool.write_conv_rows(
                    index, out[-1][final, 1:], slot_ids
                )
            )
            _commit_recurrent(tree, states, out[5:-1])
        return out[0]
