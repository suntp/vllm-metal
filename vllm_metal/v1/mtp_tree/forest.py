# SPDX-License-Identifier: Apache-2.0
"""Best-first DFlash2 proposals. Only transfer the selected frontier at handoff."""

from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import numpy as np
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.attention.impls.qwen4_verify import Q8_FRAGMENT_ROWS
from vllm_metal.v1.proposer import DraftEligibility, PendingDraftIds
from vllm_metal.v1.qwen4_mtp_policy import SuffixHistory, prompt_continuation

from .forest_budget import candidate_budget
from .frontier import MAX_POOLED_LANES, frontier
from .tree import (
    MAX_TREE_ROWS,
    DraftTree,
    allocate_nodes,
    extend_sampled_prefix,
    merge_chain,
)


@dataclass(frozen=True, slots=True)
class PendingForest(PendingDraftIds):
    owner: object = None
    caps: tuple = ()
    nodes: object = None
    budget: int = 0
    started: float = 0
    position: int = 0
    stochastic: tuple = ()
    lookups: tuple = ()
    prefix_receipt: tuple | None = None
    contexts: tuple = ()

    def stage_embeddings(self, runtime, requests):
        """Overlap mapped reads with the remaining multi-request handoff."""
        if len(self.rows) < 2 or not getattr(runtime, "ple_prefetchers", ()):
            return
        from .verify import tree_hashes

        ids, owners, paths, history = [], [], [], []
        for i, rid in enumerate(self.rows):
            state = requests.get(rid)
            if state is None or not state.token_ids:
                return
            history.append(state.token_ids[-runtime.ngram_context_len - 1 : -1])
            start = len(ids)
            ids.append(state.token_ids[-1])
            tree = self.owner.forest.get(rid)
            if tree is not None:
                ids.extend(tree.tokens)
            local = tree.paths if tree is not None else [(0,)]
            owners.extend([i] * len(local))
            paths.extend([[start + j for j in path] for path in local])
        for wrapper in runtime.ple_prefetchers:
            if not wrapper.prefetch_enabled:
                continue
            table = wrapper._inner.ple_embedding.ngram_embedding
            if hasattr(table, "stage_proposal"):
                table.stage_proposal(
                    tree_hashes(
                        wrapper,
                        np.asarray([ids], dtype=np.int64),
                        history,
                        np,
                        ids,
                        owners,
                        paths,
                    )
                )

    def resolve(self):
        # Use the existing scheduler receipt, never wait for the draft in propose().
        if self.nodes is None:
            assert not self.stochastic and len(self.lookups) == len(self.rows)
            receipt = [[] for _ in self.rows]
        else:
            receipt = self.nodes.tolist()
        quotas = None
        if self.stochastic and self.nodes.shape[1] > self.stochastic[0].shape[1]:
            quotas = [lane.pop() for lane in receipt]
        proposals = [[edge[:3] for edge in lane] for lane in receipt]
        price = self.owner.tree_budget
        if self.lookups and not self.stochastic:
            # The history is private to this request. Never substitute a
            # deterministic token into a stochastic rejection distribution.
            proposals = [
                merge_chain(edges, lookup, price.copy_probability, limit=cap)
                for edges, lookup, cap in zip(
                    proposals, self.lookups, self.caps, strict=True
                )
            ]
        masses = [[edge[2] for edge in lane] for lane in proposals]
        count = len(masses)
        key = f"forest/{count}/{self.position.bit_length()}"
        if price.concurrent_greedy and self.lookups and not all(self.lookups):
            # A confirmed copy and model probabilities are calibrated
            # separately. Keep their shared model allowance and auction
            # the slots without repricing ordinary lanes from copy hits.
            price._offer = None
            room = min(self.budget, sum(self.caps))
        else:
            room = price.choose_rows(
                key,
                masses,
                self.caps,
                self.budget,
                bool(self.stochastic),
                contexts=self.contexts,
            )
        if (
            quotas
            and self.budget
            == candidate_budget(count, self.stochastic[0].shape[1], price.adaptive)
            and abs(room - self.budget) <= 1
            and tuple(x[3] for x in quotas) == self.caps
        ):
            counts = [x[room - self.budget + 1] for x in quotas]
            price.stats["device_budgets"] += 1
        else:
            counts = allocate_nodes(masses, self.caps, room)
        model_counts = counts
        if self.stochastic and self.lookups:
            blended = [
                extend_sampled_prefix(edges, lookup, price.copy_probability, n)
                for edges, lookup, n in zip(
                    proposals, self.lookups, counts, strict=True
                )
            ]
            proposals = [edges for edges, _ in blended]
            model_counts = [n for _, n in blended]
            counts = [
                min(len(edges), n) for edges, n in zip(proposals, counts, strict=True)
            ]
            price.stats["lookup_only_nodes"] += sum(counts) - sum(model_counts)
        price.lookup = self.lookups
        if price.adaptive:
            price.history_work = sum(
                c * (n + 1) for c, n in zip(self.contexts, counts, strict=True)
            )
            price._bind_plan(f"{key}/{sum(counts)}", count + sum(counts))
        price.pending = (
            tuple(self.rows),
            f"{key}/{sum(counts)}",
            tuple(counts),
            self.started,
            price.timer() if price.timer else None,
        )
        # A target decision also labels all unfunded siblings of a
        # visited parent. Never train on children of an unseen parent.
        complete = price.concurrent_greedy and not self.stochastic
        price.last = {
            rid: lane if complete else lane[:n]
            for rid, lane, n in zip(self.rows, receipt, counts, strict=True)
        }
        draft = {}
        stats = price.stats
        for rid, n, items in zip(self.rows, counts, proposals, strict=True):
            if not n:
                continue
            tree = DraftTree(
                tuple(x[0] for x in items[:n]), tuple(x[1] for x in items[:n])
            )
            draft[rid] = tree
            stats["depth/" + str(max(map(len, tree.paths)) - 1)] += 1
            stats["branches/" + str(n - len(set(tree.parents)))] += 1
        self.owner.forest = draft
        if self.prefix_receipt is not None:
            self.owner._prefix.resolve(draft, self.prefix_receipt)
        if self.stochastic:
            ids, q, positions = self.stochastic
            self.owner.draw_cache = (
                ids,
                q,
                {rid: (i, model_counts[i]) for i, rid in enumerate(self.rows)},
            )
            # If the scheduler mixes prefill, independently verify the
            # proposed vector as fixed guesses with no rejection coupling.
            for rid, t in draft.items():
                self.owner._controller.draft_sampler.record_copy(
                    rid, positions[rid], t.tokens
                )
        self.owner._stats.num_drafted_tokens += sum(counts)
        self.owner._stats.num_drafted_request_steps += len(draft)
        stats["nodes/" + str(len(counts))] += sum(counts)
        stats["plans/" + str(len(counts))] += 1
        stats["widths/" + ",".join(map(str, counts))] += 1
        return DraftTokenIds(
            req_ids=list(draft),
            draft_token_ids=[list(t.tokens) for t in draft.values()],
        )


def propose_prompt_copy(worker, ctx):
    """Seed a forest only when the target confirms a unique prompt continuation."""
    width = min(ctx.num_speculative_tokens, MAX_TREE_ROWS - 1)
    if (
        width <= worker.depth
        or ctx.decode_reqs
        or not worker.model.nax
        or "intermediate" in ctx.prefill_result_modes
    ):
        return None
    reqs = [(p.req_id, ctx.request_states[p.req_id]) for p in ctx.prefill_reqs]
    if not worker._greedy(reqs):
        return None
    matches = []
    histories = {}
    for rid, req in reqs:
        if (
            req.generated_tokens != 1
            or worker._draft_length(rid, ctx) < width
            or worker.slots[rid][1].shape[2] != worker.model.config["sliding_window"]
            or worker._controller.draft_eligibility(req, req.token_ids[-1:])
            != DraftEligibility.ELIGIBLE
        ):
            return None
        source = prompt_continuation(req.token_ids[:-1], width + 1)
        if not source or req.token_ids[source] != req.token_ids[-1]:
            return None
        history = histories[rid] = SuffixHistory()
        history.cursor = source + 1
        history.matched_length = len(req.token_ids)
        matches.append(req.token_ids[history.cursor : history.cursor + width])
    price = worker.tree_budget = worker.greedy_budget
    price.begin_greedy(reqs)
    price.histories.update(histories)
    price.stats["prompt_copy"] += 1
    contexts = tuple(len(req.token_ids) - 1 for _, req in reqs)
    return PendingForest(
        {rid: mx.array(m, mx.int32) for (rid, _), m in zip(reqs, matches, strict=True)},
        None,
        worker,
        (width,) * len(reqs),
        None,
        candidate_budget(len(reqs), worker.depth, price.adaptive),
        perf_counter(),
        max(contexts),
        (),
        tuple(matches),
        None,
        contexts,
    )


def seeded_draft_depth(count, depth, cores, heads):
    """Skip unreachable pairs without crossing the draft reduction boundaries."""
    from vllm_metal.v1.dflash2.window import _partitions

    # The anchor is a query but has no vocabulary projection. Keep the
    # paired attention partitioning and stay above the one-tile shortlist.
    share = candidate_budget(count, depth) // count
    for keep in range(max(3, share | 1), depth, 2):
        if count * keep > Q8_FRAGMENT_ROWS and _partitions(
            cores, count, keep + 1, heads
        ) == _partitions(cores, count, depth + 1, heads):
            return keep
    return depth


def _seeded_priorities(reqs, share):
    return [
        (
            state.generated_tokens,
            state.sampling_params.seed,
            tuple(state.token_ids[-share:]),
        )
        for _, state in reqs
    ]


def _balance_pairs(reqs, caps, limits):
    """A lane with a two-token lead can give its only guess to a lagging lane."""
    # Progress is comparable only for a common output budget. A longer
    # request may have generated more tokens and still have more to do.
    ends = {state.sampling_params.max_tokens for _, state in reqs}
    if None in ends or len(ends) != 1:
        return limits
    keys = _seeded_priorities(reqs, 1)
    if len(set(keys)) != len(keys):
        return limits
    order = sorted(range(len(keys)), key=keys.__getitem__)
    for slow, fast in zip(order, reversed(order), strict=True):
        if keys[fast][0] - keys[slow][0] < 2:
            break
        if caps[slow] > 1:
            limits[slow], limits[fast] = 2, 0
    return limits


def _seeded_caps(reqs, caps, total):
    """Reserve an equal share before drawing. Avoid a partially used Q8 tile."""
    count = len(reqs)
    share, spare = divmod(total, count)
    limits = [min(share, cap) for cap in caps]
    rows = count + sum(limits)
    # Spend a remainder only if it completes a fragment. Never exceed
    # the original budget or give any lane more than its reservation.
    aligned = (rows + spare) // Q8_FRAGMENT_ROWS * Q8_FRAGMENT_ROWS
    if aligned < 2 * count or rows == aligned:
        # With only one guess per request there is no second chance for
        # a slower lane. Exchange a pair before drawing without growing
        # the batch. Keep scheduler clips and deeper proposals intact.
        if share == 1 and count > 1 and all(limits) and max(caps) > 1:
            return _balance_pairs(reqs, caps, limits)
        return limits

    # Keep at least the anchor and one proposal per live lane. Prefer
    # lagging requests for the remaining rows, independent of batch order.
    base, extra = divmod(aligned - count, count)
    if not extra:
        return [min(base, cap) for cap in limits]
    keys = _seeded_priorities(reqs, share)
    # Never use a request ID or a lane index to break an exact tie.
    cutoff = sorted(keys)[extra]
    return [
        min(cap, base + int(priority < cutoff))
        for cap, priority in zip(caps, keys, strict=True)
    ]


def propose_forest(worker, ctx, ids, scores, caps, *, reqs, emitted, greedy=False):
    started = perf_counter()
    gains = []
    bonus = []
    price = worker.tree_budget
    if greedy:
        price.begin_greedy(reqs)
    else:
        price.begin_sampling(reqs)
    for _, req in reqs:
        # Use raw conditional logits for ranking greedy guesses. Only the
        # target argmax decides which path may be committed.
        gains.append(1.0 if greedy else 1.0 / req.sampling_params.temperature)
        candidate = price.suffix(req.token_ids, req.generated_tokens)
        bonus.append(-1 if candidate is None else candidate)
    if not price.bias:
        price.bias = [0.0] * worker.depth
    sampler = None if greedy else worker._controller.draft_sampler
    stochastic = ()
    count = len(reqs)
    total = candidate_budget(count, worker.depth, price.adaptive)
    if price.seeded:
        caps = _seeded_caps(reqs, caps, total)
    pooled = sampler is not None and not price.seeded and 1 < count <= MAX_POOLED_LANES
    if sampler is not None:
        noise = mx.stack(
            [
                mx.random.gumbel(
                    shape=(worker.depth, ids.shape[2]),
                    key=sampler._key(req, 0, verify=False),
                )[: ids.shape[1]]
                for _, req in reqs
            ]
        )
        gains = [
            1.0 / sampler._draft_temperature(req.sampling_params.temperature)
            for _, req in reqs
        ]
        nodes, labels, probs = frontier(
            ids,
            scores,
            gains,
            bonus,
            noise,
            price.bias[: ids.shape[1]],
            price.slope,
            [*caps, total] if pooled else None,
        )
        stochastic = (labels, probs, {rid: s.generated_tokens for rid, s in reqs})
    elif (
        greedy
        and ctx.num_speculative_tokens > worker.depth
        and all(len(out) > worker.depth + 1 for out in emitted)
    ):
        nodes = None
    else:
        nodes = frontier(ids, scores, gains, bonus, bias=price.bias, slope=price.slope)
    if nodes is not None:
        mx.async_eval(nodes)
    contexts = tuple(seg.cache_start_pos for seg in ctx.decode_segments)
    if ctx.prefill_reqs:
        contexts += tuple(p.start_pos + len(p.token_ids) for p in ctx.prefill_reqs)
    position = max(contexts)
    price.prepare_prices(position, caps, total, stochastic=bool(stochastic))
    lookups = ()
    matches = []
    # The Metal forest stores at most 16 positions including the anchor.
    full = min(ctx.num_speculative_tokens, MAX_TREE_ROWS - 1)
    extend = greedy and full > worker.depth
    for (rid, req), out, cap in zip(reqs, emitted, caps, strict=True):
        if rid not in price.histories:
            price.histories[rid] = SuffixHistory()
        history = price.histories[rid]
        if extend:
            # Reject a partial match, a new occurrence of the same suffix,
            # and spans clipped by a state checkpoint or an output limit.
            extend = (
                history.cursor > 0
                and len(out) > worker.depth
                and len(req.token_ids) - history.matched_length == len(out)
                and req.token_ids[history.cursor : history.cursor + len(out)]
                == req.token_ids[-len(out) :]
                and worker._draft_length(rid, ctx) >= full
            )
        match = history.propose(req.token_ids, full if extend else cap, len(out))
        matches.append(match)
        extend = extend and len(match) == full

    # Keep the original auction in a mixed batch. A longer copy must not
    # displace a different request's model candidates.
    if extend:
        caps = [full] * count
    elif any(len(seq) > cap for seq, cap in zip(matches, caps, strict=True)):
        matches = [seq[:cap] for seq, cap in zip(matches, caps, strict=True)]
    if any(matches):
        price.stats["lookup_plans"] += 1
        lookups = tuple(matches)
    if nodes is None:
        # Only a batch of confirmed, full continuations can omit the
        # neural guesses. Otherwise preserve the usual hybrid proposal.
        if extend:
            price.stats["history_only"] += 1
        else:
            nodes = frontier(
                ids, scores, gains, bonus, bias=price.bias, slope=price.slope
            )
            mx.async_eval(nodes)
    # The prefix reads the emitted nodes only. It neither samples nor
    # commits outcomes, so it is independent of the proposal distribution.
    # A full-width calibration bid can record the same checked plans.
    # Clipped windows still use the ordinary path.
    receipt = None
    if (
        count == 1
        and caps[0] == ids.shape[1]
        and not lookups
        and emitted[0]
        and (isinstance(price._offer[-1], dict) or price._offer[-1] == total)
    ):
        receipt = worker.start_prefix(ctx, nodes)
    elif getattr(worker, "_prefix", None) is not None:
        worker._prefix.clear()
    return PendingForest(
        {
            rid: mx.array(matches[i], mx.int32)
            if nodes is None
            else nodes[i, : ids.shape[1], 0]
            for i, (rid, _) in enumerate(reqs)
        },
        None,
        worker,
        tuple(caps),
        nodes,
        total,
        started,
        position,
        stochastic,
        lookups,
        receipt,
        contexts,
    )
