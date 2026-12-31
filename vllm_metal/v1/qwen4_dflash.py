# SPDX-License-Identifier: Apache-2.0
"""Independent DFlash2 proposals over the Qwen4 target verifier."""

import atexit
import struct
from array import array
from collections import OrderedDict
from hashlib import sha256

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.v1.mtp_tree.cost import cost_key
from vllm_metal.v1.mtp_tree.forest import (
    propose_forest,
    propose_prompt_copy,
    seeded_draft_depth,
)
from vllm_metal.v1.mtp_tree.forest_budget import ForestBudget
from vllm_metal.v1.mtp_tree.tree import MAX_TREE_ROWS
from vllm_metal.v1.proposer import DraftEligibility, PendingDraftIds
from vllm_metal.v1.qwen4_draft_vocab import draft_prefix
from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer
from vllm_metal.v1.qwen4_replay import independent_greedy_tails
from vllm_metal.v1.sampling_policy import (
    params_allow_native_greedy,
    params_allow_native_random,
)

logger = init_logger(__name__)


class Qwen4DFlashProposer(Qwen4MTPProposer):
    archive_prefixes = False
    _snapshot_header = struct.Struct("<Q32s")

    @classmethod
    def build(cls, runner):
        from pathlib import Path

        from vllm_metal.metal import get_ops
        from vllm_metal.v1.dflash2.model import DFlash2Model

        spec = runner.vllm_config.speculative_config
        worker = cls(drafter=None, controller=runner._spec_decode_controller)
        adapter = runner._model_adapter
        text = adapter.text_model(runner.model)
        embed = adapter._target_backbone(runner.model).embed_tokens
        head = (
            getattr(runner.model, "lm_head", None)
            or getattr(text, "lm_head", None)
            or embed.as_linear
        )
        worker.model = DFlash2Model(spec.model, embed, head)
        # Full-graph replay remains separate from the checked recurrent prefix.
        worker._prefix_body = (
            adapter._target_backbone(runner.model)
            if runner.vllm_config.lora_config is None
            else None
        )
        worker._prefix = None
        adapter.dflash_layers = worker.model.layers_to_capture
        worker.config_cache = runner.cache_config
        worker.lanes = runner.scheduler_config.max_num_seqs
        worker.block_verification = spec.rejection_sample_method == "block"
        worker.forest = {}
        worker.draw_cache = None
        worker.copy_width = min(MAX_TREE_ROWS, spec.num_speculative_tokens + 1)
        worker.depth = min(
            spec.num_speculative_tokens, worker.model.config["block_size"] - 1
        )
        worker.slots = {}
        worker._ring = None
        worker.snapshots = OrderedDict()
        worker.snapshot_bytes = 0
        checkpoint = runner._model_lifecycle.checkpoint_dir
        signature = cost_key(
            checkpoint, text.args, mx.device_info(), runner.vllm_config
        )
        if worker.block_verification:
            signature += ":block"
        cores = get_ops().detected_gpu_core_count()
        tf32 = bool(mx.config.get("MLX_ENABLE_TF32", 1))
        adaptive = bool(getattr(spec, "_metal_adaptive_verification", False))
        version = 5 if adaptive else 4
        key = (
            f"DFlash2Forest:v{version}:{cores}:{int(tf32)}:{spec.draft_sample_method}:"
            + signature
            + cost_key(
                Path(spec.model), text.args, mx.device_info(), runner.vllm_config
            )
        )
        worker.sampled_budget = ForestBudget(
            key + ":sampled:recurrent", cores=cores, tf32=tf32, adaptive=adaptive
        )
        worker.tree_budget = worker.sampled_budget
        worker.greedy_budget = ForestBudget(
            key + ":greedy:recurrent", cores=cores, tf32=tf32, adaptive=adaptive
        )
        for budget in (worker.tree_budget, worker.greedy_budget):
            budget.timer = getattr(get_ops(), "VerificationClock", None)
            atexit.register(budget.save)
        logger.info("Qwen4 independent DFlash2 target taps %s", adapter.dflash_layers)
        return worker

    def _kv_bytes_per_token(self):
        return self.model.history_token_bytes

    def _account_history(self):
        self.cache_budget.used_bytes = (
            self._ring[1].nbytes
            if self._ring is not None
            else sum(hist.nbytes for _, hist in self.slots.values())
        )
        self.cache_budget.used_bytes += self.snapshot_bytes
        self.cache_budget.peak_bytes = max(
            self.cache_budget.peak_bytes, self.cache_budget.used_bytes
        )

    def release_requests(self, req_ids: set[str]) -> None:
        if getattr(self, "_prefix", None) is not None and req_ids:
            self._prefix.clear()
        previous = len(self.slots)
        for rid in req_ids:
            self.slots.pop(rid, None)
            self.forest.pop(rid, None)
            self.sampled_budget.histories.pop(rid, None)
            self.greedy_budget.histories.pop(rid, None)
        super().release_requests(req_ids)
        if len(self.slots) == previous:
            return
        if self._ring is not None:
            self._ring = None
            # Detach survivors once on a shrinking batch. A lazy view
            # would otherwise keep the departed lanes' physical KV alive.
            for rid, (end, history) in self.slots.items():
                self.slots[rid] = end, mx.contiguous(history)
            if self.slots:
                mx.async_eval(*(view for _, view in self.slots.values()))
        self._account_history()

    def clear_cache(self):
        if getattr(self, "_prefix", None) is not None:
            self._prefix.clear()
        self.snapshots.clear()
        self.snapshot_bytes = 0
        self.forest.clear()
        self.sampled_budget.histories.clear()
        self.greedy_budget.histories.clear()
        self.draw_cache = None
        self._ring = None
        self._ahead = None
        self.slots.clear()
        super().clear_cache()
        self._account_history()

    def can_overlap(self, scheduled):
        return False

    def bind_tree(self, segments, reqs, enabled):
        from .mtp_tree.tree import DraftTree
        from .mtp_tree.verify import TreeBatch

        prior, self.forest = self.forest, {}
        cached, self.draw_cache = self.draw_cache, None
        if not prior:
            return super().bind_tree(segments, reqs, enabled)
        self.tree_current = None
        greedy = self._greedy(reqs)
        if not enabled or not segments or not (greedy or self._native(reqs)):
            return None
        # A sampled forest can temporarily collapse to one child per
        # request. Keep its proposal law and GDN tape on the same path
        # across that step. Plain pairs have no forest draw cache.
        longest = max(len(s.draft_token_ids) for s in segments)
        if not longest or (longest == 1 and cached is None and not greedy):
            return None
        trees = []
        for seg in segments:
            tokens = tuple(seg.draft_token_ids)
            t = prior.get(seg.req_id)
            if tokens and (t is None or tokens != t.tokens[: len(tokens)]):
                raise RuntimeError("Scheduled DFlash2 nodes differ from proposal")
            trees.append(DraftTree(tokens, t.parents[: len(tokens)] if tokens else ()))
        self.tree_current = TreeBatch(segments, reqs, trees=trees)
        self.tree_current.greedy = greedy
        self.tree_current.linear_copy = greedy and all(
            len(t.tokens) > self.depth and t.parents == tuple(range(len(t.tokens)))
            for t in trees
        )
        self.tree_current.adaptive = getattr(self.tree_budget, "adaptive", False)
        if getattr(self, "_prefix", None) is not None:
            self._prefix.bind(self.tree_current)
        self.tree_current.block_verification = self.block_verification
        if cached is not None:
            labels, probabilities, lanes = cached
            if all(seg.req_id in lanes for seg in segments):
                indices, model_counts = zip(
                    *(lanes[seg.req_id] for seg in segments), strict=True
                )
                self.tree_current.proposal = labels, probabilities, indices
                if any(
                    n < len(t.tokens) for n, t in zip(model_counts, trees, strict=True)
                ):
                    # Lookup-only nodes participate in traversal and state
                    # writes, but are never draws from the draft distribution.
                    self.tree_current.proposal_parents = mx.array(
                        [
                            p
                            for n, t in zip(model_counts, trees, strict=True)
                            for p in (
                                -1,
                                *t.parents[:n],
                                *([-1] * max(0, len(t.tokens) - n)),
                            )
                        ],
                        mx.int32,
                    )
        self.tree_budget.stats["bound/" + str(len(trees))] += 1
        return self.tree_current

    def bind_pair(self, segments, reqs):
        from vllm_metal.v1.mtp_tree.verify import TreeBatch

        if (
            self.tree_current is None
            and segments
            and all(len(s.draft_token_ids) == 1 for s in segments)
            and self._controller.draft_sampler is None
            and self._native(reqs)
        ):
            self.tree_current = TreeBatch(segments, reqs, branched=False)

    @staticmethod
    def _greedy(reqs):
        return bool(reqs) and params_allow_native_greedy(
            [r.sampling_params for _, r in reqs],
            [r.generated_tokens for _, r in reqs],
        )

    def _native(self, reqs):
        ps = [r.sampling_params for _, r in reqs]
        seeded = any(p.seed is not None for p in ps)
        if seeded:
            # A sampled tree must retain its conditional probabilities
            # through block rejection. Leave other policies on the chain.
            from .mtp_tree.sampling import supports_block_draw

            if not (
                self.block_verification
                and not self.sampled_budget.adaptive
                and self._controller.draft_sampler is not None
                and all(p.seed is not None for p in ps)
                and supports_block_draw(ps, self.model.config["vocab_size"])
            ):
                return False
        return all(p.temperature > 0 for p in ps) and params_allow_native_random(
            ps, [r.generated_tokens for _, r in reqs], allow_seed=seeded
        )

    def _seeded_depth(self, count):
        return seeded_draft_depth(
            count,
            self.depth,
            self.sampled_budget.cores,
            self.model.config["num_key_value_heads"],
        )

    def dispatch_tree_ahead(self, tree, hidden, reqs):
        prior = []
        for seg in tree.segments:
            slot = self.slots.get(seg.req_id)
            if (
                slot is None
                or slot[0] != seg.cache_start_pos
                or slot[1].shape[2] != self.model.config["sliding_window"]
            ):
                return
            prior.append(slot[1])
        sizes = tree.result[:, 0]
        anchors = mx.take_along_axis(tree.result, sizes[:, None], axis=1)[:, 0]
        starts = mx.array([seg.cache_start_pos for seg in tree.segments], mx.int32)
        ordered = hidden.reshape(-1, hidden.shape[-1])[tree.rows]
        depth = self.depth if tree.dynamic else tree.max_rows - 1 - int(tree.branched)
        from .dflash2.window import CAPACITY, WINDOW, reserve

        ring = None
        offsets = None
        # Views in self.slots also cover arbitrary request order and fallback.
        # Only a complete, unchanged live batch can reuse physical storage.
        if (
            tree.dynamic
            and self.model.nax
            and depth > 1
            and (depth + 1) % 2 == 0
            and tree.max_rows <= CAPACITY - WINDOW
            and len(prior) == len(self.slots)
            and self.snapshot_bytes
            + len(prior) * (CAPACITY + WINDOW) * self.model.history_token_bytes
            <= self.cache_budget.limit_bytes
        ):
            order = tuple((seg.req_id, seg.cache_start_pos) for seg in tree.segments)
            if self._ring is not None and self._ring[0] == order:
                _, bank, offsets = self._ring
                self.tree_budget.stats["ring_reuse"] += 1
            else:
                bank = reserve(prior)
                offsets = (0,) * len(prior)
                self.tree_budget.stats["ring_start"] += 1
            ring = bank, mx.array(offsets, mx.int32)
            if (
                not tree.greedy
                and self.sampled_budget.seeded
                and all(r.sampling_params.seed is not None for _, r in reqs)
            ):
                depth = self._seeded_depth(len(reqs))

        history, ids, scores = self.model.advance(
            ordered,
            prior,
            starts,
            sizes,
            anchors,
            draft_prefix(reqs),
            width=tree.max_rows,
            steps=depth + 1,
            starts_in_batch=tree.starts if len(set(tree.widths)) > 1 else None,
            compiled=True,
            ring=ring,
        )
        # Preserve all accepted history even if the next proposal can be
        # answered by lookup alone. Scoring stays lazy until we know that
        # the source still matches; a rejection evaluates the normal graph.
        if tree.greedy and all(len(t.tokens) > self.depth for t in tree.trees):
            mx.async_eval(history)
        else:
            mx.async_eval(history, ids, scores)
        self._ahead = tree.segments, history, ids, scores, offsets
        self.tree_budget.stats["ahead"] += 1

    def _snapshot_key(self, ctx, p, end):
        """Keep distinct tails that share their last complete physical page."""
        state = ctx.request_states.get(p.req_id)
        if (
            state is None
            or p.lora_id is not None
            or state.mrope_position_delta is not None
        ):
            return None
        identity = getattr(state, "draft_prefix_hashes", None)
        if identity is not None:
            # Use only complete prompt hashes. vLLM includes cache salt,
            # token content and ancestry in the chain, even across remaps.
            unit, hashes = identity
            complete, tail = divmod(end, unit)
            if tail or not 0 < complete <= len(hashes):
                return None
            return (end, hashes[complete - 1])
        count = end // self.config_cache.block_size
        ids = p.full_prompt_token_ids or state.token_ids
        if not count or not ids or len(ids) < end:
            return None
        # The scheduler may copy the last partial page onto a private GDN
        # slot. The last complete page identifies the shared backing, but
        # different prompts can reach the same length on different suffixes.
        for group, blocks in enumerate(state.block_ids):
            if count <= len(blocks) and (page := blocks[count - 1]):
                digest = sha256(array("I", ids[:end])).digest()
                return group, page, end, digest
        return None

    @property
    def max_snapshot_bytes(self):
        return self._snapshot_header.size + (
            self.model.config["sliding_window"] * self.model.history_token_bytes
        )

    def export_snapshot(self, digest: bytes):
        """Freeze a committed sliding window before the tier starts file I/O."""
        for key in reversed(self.snapshots):
            if len(key) != 2 or key[1] != digest:
                continue
            end = key[0]
            data = self._window(self.snapshots[key])
            if data.dtype != mx.bfloat16 or data.nbytes != (
                min(end, self.model.config["sliding_window"])
                * self.model.history_token_bytes
            ):
                return None
            header = self._snapshot_header.pack(end, sha256(digest).digest())
            return header, memoryview(mx.contiguous(data).view(mx.uint16)).cast("B")
        return None

    def import_snapshot(self, digest: bytes, payload: bytearray) -> None:
        """Publish only complete, verified windows under the salted prefix key."""
        import numpy as np

        header = self._snapshot_header
        if len(payload) < header.size:
            return
        end, identity = header.unpack_from(payload)
        cfg = self.model.config
        window = cfg["sliding_window"]
        count = min(end, window)
        if (
            not end
            or end % self.config_cache.block_size
            or sha256(digest).digest() != identity
            or len(payload) != header.size + count * self.model.history_token_bytes
        ):
            return
        key = end, digest
        if key in self.snapshots:
            return
        values = mx.array(np.frombuffer(payload, np.uint16, offset=header.size))
        shape = (
            cfg["num_hidden_layers"],
            2 * cfg["num_key_value_heads"],
            count,
            cfg["head_dim"],
        )
        self.snapshots[key] = (values.view(mx.bfloat16).reshape(shape),)
        self._trim_snapshots(window)
        self._account_history()
        logger.info("DFlash2 restored %d draft rows at prefix %d", count, end)

    def _collect_batch(self, ctx, h):
        batch = []
        for (rid, _state), seg, accepted in zip(
            ctx.decode_reqs, ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            if accepted:
                batch.append(
                    (
                        rid,
                        seg.cache_start_pos,
                        h[seg.start_row : seg.start_row + len(accepted)],
                        accepted[-1],
                    )
                )
        for j, p in enumerate(ctx.prefill_reqs):
            if p.start_pos and p.req_id not in self.slots:
                self.tree_budget.stats["prefix_attempts"] += 1
                key = self._snapshot_key(ctx, p, p.start_pos)
                snap = self.snapshots.get(key) if key is not None else None
                if snap is not None:
                    self.tree_budget.stats["prefix_restored"] += 1
                    self.slots[p.req_id] = (p.start_pos, self._window(snap))
                    self.snapshots.move_to_end(key)
            off = ctx.cu_seqlens[ctx.num_decode_segments + j]
            batch.append((p.req_id, p.start_pos, h[off : off + len(p.token_ids)], None))
        return batch

    def _window(self, parts):
        if len(parts) == 1:
            return parts[0]
        width = self.model.config["sliding_window"]
        # The leading chunk can straddle the rolling boundary. Trim it
        # before concatenation to write the final contiguous window once.
        first, *tail = parts
        needed = width - sum(a.shape[2] for a in tail)
        return mx.concatenate([first[:, :, -needed:], *tail], axis=2)

    def _trim_snapshots(self, window):
        # Count each shared tensor once, including any unused leading rows
        # of a partially retained chunk. A live lane can hold two windows.
        limit = max(
            0,
            self.cache_budget.limit_bytes
            - 2 * self.lanes * window * self.model.history_token_bytes,
        )
        seen = set()
        used = kept = 0
        for parts in reversed(self.snapshots.values()):
            size = 0
            for part in parts:
                if id(part) not in seen:
                    size += part.nbytes
                    seen.add(id(part))
            if used + size > limit:
                break
            used += size
            kept += 1
        while len(self.snapshots) > kept:
            self.snapshots.popitem(last=False)
        self.snapshot_bytes = used

    def _snapshot_tails(self, ctx, batch, prompts, unit):
        """Offsets from the end, oldest first, for one projection per window."""
        if not prompts or not self.config_cache.enable_prefix_caching:
            return {}
        tails = {}
        checkpoints = getattr(ctx, "prompt_checkpoints", None) or {}
        for rid, start, features, _ in batch:
            size = features.shape[0]
            if rid not in prompts or size <= unit:
                continue
            end = start + size
            # The exact end, when aligned, is saved separately as the live window.
            offsets = [(end - 1) % unit + 1]
            boundary = checkpoints.get(rid)
            if boundary is not None and start < boundary < end - offsets[0]:
                offsets.insert(0, end - boundary)
            if self.archive_prefixes:
                # Disk transfers use a whole target page, possibly before both cuts.
                distance = end % self.config_cache.block_size
                if offsets[0] < distance < size:
                    offsets.insert(0, distance)
            tails[rid] = offsets
        return tails

    def _project_history(self, batch, ends, tails, window, independent):
        features = []
        positions = []
        for (rid, _, x, _), end in zip(batch, ends, strict=True):
            n = min(window + tails.get(rid, (0,))[0], x.shape[0])
            features.append(x[-n:])
            positions.append(mx.arange(end - n, end))
        if independent:
            return [
                self.model.history_keys(x, pos)
                for x, pos in zip(features, positions, strict=True)
            ]
        packed = self.model.history_keys(
            mx.concatenate(features), mx.concatenate(positions)
        )
        windows = []
        offset = 0
        for x in features:
            length = x.shape[0]
            windows.append(packed[:, :, offset : offset + length])
            offset += length
        return windows

    def _append_batch(self, ctx, batch):
        window = self.model.config["sliding_window"]
        unit = self.config_cache.prefix_match_unit or self.config_cache.block_size
        prompts = {p.req_id: p for p in ctx.prefill_reqs}
        ends = [pos + x.shape[0] for _, pos, x, _ in batch]
        tails = self._snapshot_tails(ctx, batch, prompts, unit)
        independent = len(prompts) == len(batch) and independent_greedy_tails(
            prompts.values()
        )
        windows = self._project_history(batch, ends, tails, window, independent)
        for (rid, pos, _, _), fresh, end in zip(batch, windows, ends, strict=True):
            old = self.slots.get(rid)
            p = prompts.get(rid)
            if rid in tails:
                for tail in tails[rid]:
                    snap_end = end - tail
                    snap_key = self._snapshot_key(ctx, p, snap_end)
                    if snap_key is None:
                        continue
                    seq = fresh[:, :, :-tail][:, :, -window:]
                    if seq.shape[2] < window and old is not None and old[0] == pos:
                        seq = self._window((old[1], seq))
                    if seq.shape[2] == min(window, snap_end):
                        self.snapshots[snap_key] = (mx.contiguous(seq),)
                        self.snapshots.move_to_end(snap_key)

                fresh = fresh[:, :, -window:]
            n = fresh.shape[2]
            key = self._snapshot_key(ctx, p, end) if p and not end % unit else None
            if key is not None:
                # Keep only the private suffix. The active input is still a
                # single contiguous window, consumed by both draft paths.
                fresh = mx.contiguous(fresh)
            parts = (fresh,)
            if old is not None and old[0] == pos and n < window:
                prev = self._snapshot_key(ctx, p, pos) if key is not None else None
                prior = self.snapshots.get(prev, (old[1],))
                keep = window - n
                start = len(prior)
                while start and keep > 0:
                    start -= 1
                    keep -= prior[start].shape[2]
                parts = (*prior[start:], fresh)
            live = self._window(parts) if len(parts) > 1 else mx.contiguous(fresh)
            self.slots[rid] = (end, live)
            if key is not None and live.shape[2] == min(end, window):
                self.snapshots[key] = parts
                self.snapshots.move_to_end(key)
        if prompts:
            self._trim_snapshots(window)
        return ends

    def start_prefix(self, ctx, nodes):
        if self._prefix_body is not None:
            try:
                import vllm_metal.metal._tree_ops  # noqa: F401

                from .mtp_tree.prefix import RecurrentPrefix
            except ImportError:
                logger.debug("Optional DFlash2 replay unavailable", exc_info=True)
            else:
                self._prefix = RecurrentPrefix.create(
                    self._prefix_body, self.depth, self.tree_budget.stats
                )
            self._prefix_body = None
        if self._prefix is not None:
            self._prefix.stats = self.tree_budget.stats
            rid, req = ctx.decode_reqs[0]
            return self._prefix.start(rid, req, ctx.decode_token_ids[0][-1], nodes)
        return None

    def _propose(self, ctx):
        # Both auctions learn from the accepted path, but capture and
        # replay checks do not represent the cost of a steady window.
        verified_tree = self.tree_current is not None
        self.tree_budget.observe(
            ctx, checking_prefix=getattr(self.tree_current, "prefix_calibration", False)
        )
        self.tree_current = None
        self._tree_next = ()
        self._tree_history = {}
        self._tree_scores = None
        ahead, self._ahead = self._ahead, None
        self._ring = None
        h = ctx.target_hidden_states
        if h is None or not self.cache_budget.limit_bytes:
            return None
        batch = self._collect_batch(ctx, h.reshape(-1, h.shape[-1]))
        if not batch:
            return None
        # Reserve a complete sliding window per live lane before append.
        live = set(self.slots).union(rid for rid, *_ in batch)
        capacity = self.model.history_token_bytes * self.model.config["sliding_window"]
        if len(live) * capacity > self.cache_budget.limit_bytes:
            self.tree_budget.stats["budget_denied"] += 1
            return None
        roots = list(ctx.verify_state_roots or ())
        if (
            ahead is not None
            and ahead[0] is ctx.decode_segments
            and not ctx.prefill_reqs
            and len(batch) == len(ctx.decode_segments)
        ):
            from .dflash2.window import CAPACITY, logical_history

            ends = []
            offsets = []
            for i, (rid, start, x, _) in enumerate(batch):
                end = start + x.shape[0]
                ends.append(end)
                if ahead[4] is None:
                    history = ahead[1][:, i]
                else:
                    origin = (ahead[4][i] + x.shape[0]) % CAPACITY
                    offsets.append(origin)
                    history = logical_history(ahead[1], i, origin)
                self.slots[rid] = end, history
            if offsets:
                order = tuple(
                    (item[0], end) for item, end in zip(batch, ends, strict=True)
                )
                self._ring = order, ahead[1], tuple(offsets)
        else:
            ahead = None
            ends = self._append_batch(ctx, batch)
            roots.extend(self.slots[rid][1] for rid, *_ in batch)
        self._account_history()
        if roots:
            mx.async_eval(*roots)
        # Resume a running tree across admission. During initial prompt
        # assembly, siblings may join across several steps before a tree
        # exists. Keep the original sampling order for that whole batch.
        if ctx.prefill_reqs and not verified_tree:
            return propose_prompt_copy(self, ctx)
        if not ctx.num_speculative_tokens or not all(ctx.decode_token_ids):
            return None

        # All accepted rows have already been appended. A final prompt row
        # supplies an anchor just like the last accepted token of a decode.
        requests = ctx.decode_reqs
        emitted = ctx.decode_token_ids
        if ctx.prefill_reqs:
            if "intermediate" in ctx.prefill_result_modes:
                return None
            requests = [
                *requests,
                *((p.req_id, ctx.request_states[p.req_id]) for p in ctx.prefill_reqs),
            ]
            emitted = [*emitted, *((token,) for token in ctx.prefill_token_ids)]
        if any(
            self._controller.draft_eligibility(r, t) != DraftEligibility.ELIGIBLE
            for (_, r), t in zip(requests, emitted, strict=True)
        ):
            return None
        reqs = tuple(rid for rid, *_ in batch)
        lengths = [self._draft_length(rid, ctx) for rid in reqs]
        cap = min(self.model.config["block_size"] - 1, *lengths)
        caps = [min(self.depth, length) for length in lengths]
        if not any(caps):
            return None
        greedy = self._greedy(requests)
        native = greedy or self._native(requests)
        sampler = self._controller.draft_sampler
        dynamic = (
            native
            and self.depth > 1
            and min(ends) >= self.model.config["sliding_window"]
            and self.model.nax
        )
        if not dynamic and (ctx.prefill_reqs or not cap):
            return None
        width = self.depth if dynamic else cap if sampler is not None else 1
        depth = width
        if ahead is not None and (
            ahead[2].shape[1] == depth
            or (
                dynamic
                and not greedy
                and all(r.sampling_params.seed is not None for _, r in requests)
                and ahead[2].shape[1] == self._seeded_depth(len(reqs))
            )
        ):
            ids, scores = ahead[2:4]
            self.tree_budget.stats["ahead_consumed"] += 1
        else:
            ids, scores = self.model.score_batch(
                [self.slots[r][1] for r in reqs],
                [row[-1] for row in emitted],
                ends,
                depth + 1,
                draft_prefix(requests),
            )
        if dynamic:
            # Keep plan pricing, GPU timestamps and the buffer submission
            # scope on the same budget until this proposal is consumed.
            self.tree_budget = self.greedy_budget if greedy else self.sampled_budget
            return propose_forest(
                self,
                ctx,
                ids,
                scores,
                caps,
                reqs=requests,
                emitted=emitted,
                greedy=greedy,
            )
        if sampler is not None:
            packed = sample_candidates(
                ids, scores, requests, sampler, self.model.config["vocab_size"]
            )
            roots = [x for rid in reqs for x in sampler.roots(rid)]
            if roots:
                mx.async_eval(*roots)
        else:
            packed, _ = choose_candidates(ids, scores)
        mx.async_eval(packed)
        self._stats.num_drafted_tokens += packed.size
        self._stats.num_drafted_request_steps += len(reqs)
        return PendingDraftIds(
            {rid: packed[i] for i, rid in enumerate(reqs)},
            packed if width == 1 else None,
        )


def choose_candidates(ids, scores, parents=()):
    """Walk candidate indices, using the preceding rank as the selector row."""
    lanes, depth, _ = ids.shape
    prev = mx.zeros((lanes,), mx.int32)
    lane = mx.arange(lanes)
    tokens = []
    alt = []
    probability = []
    for step in range(depth):
        logits = scores[lane, step, prev]
        prev = mx.argmax(logits, axis=-1)
        token = ids[lane, step, prev]
        tokens.append(token)
        if parents:
            other = mx.argmax(
                mx.where(ids[:, step] == token[:, None], -mx.inf, logits), axis=-1
            )
            alt.append(ids[lane, step, other])
            probability.append(mx.softmax(logits, axis=-1)[lane, other])
    mass = None
    if parents:
        parent = mx.array(parents, mx.int32)
        tokens.append(mx.stack(alt, axis=1)[lane, parent])
        mass = mx.stack(probability, axis=1)[lane, parent, None]
    return mx.stack(tokens, axis=1).astype(mx.int32), mass


def sample_candidates(ids, scores, reqs, sampler, vocab):
    """Use the existing p/q rejection verifier with conditional DFlash2 logits."""
    lanes, depth, _ = ids.shape
    prev = mx.zeros((lanes,), mx.int32)
    rows = mx.arange(lanes)
    result = []
    for step in range(depth):
        candidates = ids[:, step]
        logits = mx.full((lanes, vocab), -mx.inf, dtype=mx.float32)
        logits[rows[:, None], candidates] = scores[rows, step, prev]
        token = sampler.propose(logits, reqs, step)
        prev = mx.argmax(candidates == token[:, None], axis=1)
        result.append(token)
    return mx.stack(result, axis=1)
