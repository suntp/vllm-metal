# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import pytest

from vllm_metal.v1.mtp_tree import cost
from vllm_metal.v1.mtp_tree.forest_budget import ForestBudget


@pytest.fixture(autouse=True)
def isolated_costs(tmp_path, monkeypatch):
    monkeypatch.setattr(cost.Path, "home", lambda: tmp_path)


def test_tree_reprices_stale_cache_and_clips_to_reservation(monkeypatch):
    clock = 0.0
    monkeypatch.setattr(cost, "perf_counter", lambda: clock)

    def run(budget, seconds, steps):
        nonlocal clock
        for _ in range(steps):
            width = budget.select(("r",), [12345], 2, "random")
            assert 1 <= width <= 2
            clock += seconds * width
            budget.observe(
                SimpleNamespace(
                    prefill_reqs=[],
                    decode_reqs=[("r", None)],
                    decode_segments=[SimpleNamespace(draft_token_ids=[1] * width)],
                    decode_token_ids=[[1, 3]],
                )
            )
        return width

    first = cost.Budget("signature")
    assert run(first, 0.01, 12) == 1
    first.save()
    restored = cost.Budget("signature")
    assert restored.prior and not cost.Budget("different").prior
    # A new lane's setup counts for acceptance, not steady-state pricing.
    run(restored, 0.25, 1)
    assert sum(c["lanes"] for c in restored.reward.values()) == 1
    assert not any(restored.samples.values())
    run(restored, 0.04, 3)
    assert restored.stats["stale"] == 1


def test_tree_cost_key_ignores_ephemeral_ple_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda _: "1")
    (tmp_path / "config.json").write_text("{}")
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            cache_dtype="auto", mamba_ssm_cache_dtype="float32", block_size=16
        ),
        model_config=SimpleNamespace(dtype="bfloat16"),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=1024),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        kv_transfer_config=None,
    )
    args = SimpleNamespace(ple_storage={"manifest": "tmp1", "cache_rows": 0})
    original = cost.cost_key(tmp_path, args, {}, config)
    args.ple_storage["manifest"] = "tmp2"
    assert cost.cost_key(tmp_path, args, {}, config) == original
    args.ple_storage["cache_rows"] = 64
    assert cost.cost_key(tmp_path, args, {}, config) != original


def test_marginal_budget_preserves_lane_and_clips_weak_peer():
    budget = cost.Budget("lanes")
    ids = ("weak", "strong")
    budget.lanes = {"weak": (20, 1, 1, 0), "strong": (20, 20, 20, 20)}
    budget.pending = (ids, "random/2/10/1", 1, 0, None)
    budget.samples["random/2/10/1"].extend([(0.01, 0.009)] * 3)
    budget.samples["random/2/10/2"].extend([(0.014, 0.013)] * 3)
    budget.primary["random/2/10"].update(lanes=20, hits=10)
    assert budget.allocate(ids, [2, 2], 1) == [1, 2]
    budget.pending = (ids, "random/2/10/1", 1, 0, None)
    assert budget.allocate(ids, [2, 1], 1) is None


def test_equal_width_topologies_price_only_reachable_bonuses(monkeypatch):
    clock = 0.0
    monkeypatch.setattr(cost, "perf_counter", lambda: clock)
    budget = cost.Budget("shape")
    for good in (True, False):
        for _ in range(48):
            width = budget.select(("rid",), [4096], 3, "random")
            deep = budget.linear_three
            clock += 0.01 * (2 if deep and not good else 1)
            emitted = [1, 2, 3, 4][: width + 1] if deep else [1, 2, 3][: width + 1]
            budget.observe(
                SimpleNamespace(
                    prefill_reqs=[],
                    decode_reqs=[("rid", None)],
                    decode_segments=[
                        SimpleNamespace(draft_token_ids=[1, 2, 3][:width])
                    ],
                    decode_token_ids=[emitted],
                )
            )
        assert deep is good


def test_restarted_budget_reconsiders_an_expensive_chain():
    b = cost.Budget("prior")
    key = "random/1/13"
    b.samples[key + "/1"].extend([(0.01, 0.009)] * 6)
    b.validated.add(key + "/1")
    b.primary[key].update(hits=1, lanes=4)
    b.reward[key + "/1"].update(lanes=4)
    b.prior = {key + "/2": 0.05, key + "/3": 0.06, key + "/chain": 0.018}
    assert b.select(("r",), [4096], 3, "random") == 1
    b.primary[key].update(hits=16, lanes=16)
    assert b.select(("r",), [4096], 3, "random") == 3 and b.linear_three


def test_forest_history_promotion_preserves_siblings_and_prices_full_width():
    from vllm_metal.v1.mtp_tree.tree import extend_sampled_prefix, merge_chain

    b = ForestBudget("test")
    # Promote the second root child, insert a new grandchild, preserve
    # the first root and its existing lower-probability child when funded.
    edges = [(1, 0, 6_000_000), (2, 0, 4_000_000), (3, 1, 3_000_000), (4, 2, 1_000_000)]
    x = merge_chain(edges, [2, 9], 0.9)
    assert [(t, p) for t, p, _ in x] == [(2, 0), (9, 1), (1, 0), (3, 3)]
    # A promoted root leaves 10% for its sibling. The sibling's child
    # still has conditional chance 1/2, so its joint bid must halve too.
    assert [mass for _, _, mass in x] == [9_000_000, 8_100_000, 1_000_000, 500_000]
    # A confirmed history chain may use the entire budget without a
    # neural proposal. Every prefix must still be a valid target path.
    chain = merge_chain([], [4, 7, 9, 1], 0.9, limit=3)
    assert [(t, p) for t, p, _ in chain] == [(4, 0), (7, 1), (9, 2)]
    # Changing the first discarded draw must not change which model
    # proposals the target tests. Even a matching copy stays lookup-only.
    kept, sampled = extend_sampled_prefix(edges, [1, 9, 6], 0.55, 4)
    assert sampled == 2
    assert [(t, p) for t, p, _ in kept] == [(1, 0), (2, 0), (9, 1), (6, 3)]
    replaced = [*edges[:2], (9, 1, 3_000_000), edges[3]]
    assert extend_sampled_prefix(replaced, [1, 9, 6], 0.55, 4) == (kept, sampled)
    for n, ms in [(4, 5), (3, 4.5), (5, 7)]:
        b.samples[f"key/{n}"].extend([(ms, ms * 0.8)] * 4)
    caps = [3, 3]
    weak = [[9_000_000, 10, 0]] * 2
    assert b.choose_rows("key", weak, caps, 4, False) == 3
    assert b.choose_rows("key", [[9_000_000] * 3] * 2, caps, 4, False) == 4
    assert b.choose_rows("key", weak, caps, 4, True) == 3
    assert b.choose_rows("key", [[9_000_000] * 3] * 2, caps, 4, True) == 4
    # The last possible draw might make the entire window attractive,
    # but cannot be consulted after the preceding draw was not funded.
    b.samples["key/5"].clear()
    # Replay may bypass the timestamped input. An old GPU timestamp
    # must not hide the lower elapsed cost of subsequent windows.
    b.samples["key/5"].extend([(7, 6)] + [(5, 0)] * 3)
    bids = [[5_000_000, 2_000_000, 2_000_000], [5_000_000, 2_000_000]]
    assert b.choose_rows("key", bids, [3, 2], 4, False) == 5
    assert b.choose_rows("key", bids, [3, 2], 4, True) == 3
    b.bias = [0.0]
    # A rejected, already capped prediction has no local gradient.
    b.labels.append((0, (8192 << 16) | 62258, 0))
    b.refit()
    assert b.slope == 1.0 and b.bias == [0.0]
    b.labels.append((0, (32767 << 16) | 62258, 0))
    b.refit()
    assert 0 < b.slope < 1 and b.bias[0] < 0


def test_greedy_stream_isolates_feedback_but_keeps_device_prices():
    from vllm_metal.v1.mtp_tree.forest import PendingForest

    budget = ForestBudget("test")
    first = [("a", None)]
    budget.begin_greedy(first)
    budget.histories["a"] = object()
    budget.bias = [0.5, -0.5]
    budget.slope = 0.7
    budget.copy_hits = budget.copy_trials = 3
    budget.labels.append((0, 0, 1))
    budget.cycles = 1
    budget.begin_greedy(first)
    assert budget.bias == [0.5, -0.5] and budget.copy_trials == 3

    # Make a smaller window look much cheaper, even for a reachable child.
    key = "forest/1/1"
    for width in (1, 2):
        budget.samples[f"{key}/{width}"].extend([(width, 0.0)] * 4)
    budget.begin_greedy([("b", None)])
    assert not budget.bias and budget.slope == 1.0
    assert not budget.labels and not budget.cycles
    assert budget.copy_probability == 0.5
    bids = [[9_000_000, 1_000_000]]
    budget.prepare_prices(1, [2], 2, stochastic=False)
    assert budget.choose_rows(key, bids, [2], 2, False) == 2
    assert budget.choose_rows(key, bids, [1], 2, False) == 1
    assert budget.choose_rows(key, bids, [2], 2, True) == 1

    # Device costs and priming from another group must not affect this group.
    group = [("a", None), ("b", None)]
    budget.begin_greedy(group)
    budget.histories.update(dict(group))
    # A target draw also labels an omitted sibling. Never treat that match
    # as committed, or label its descendants.
    budget.bias = [0.0] * 6
    feature = (32767 << 16) | 32768
    siblings = [[i, 0, 6 - i, feature] for i in range(6)]
    worker = SimpleNamespace(
        tree_budget=budget,
        _stats=SimpleNamespace(num_drafted_tokens=0, num_drafted_request_steps=0),
    )
    pending = PendingForest(
        rows=dict(group),
        owner=worker,
        caps=(6, 6),
        budget=10,
        nodes=SimpleNamespace(tolist=lambda: [siblings, siblings]),
        position=1,
    )
    draft = pending.resolve()
    segments = [SimpleNamespace(draft_token_ids=ids) for ids in draft.draft_token_ids]
    assert 5 not in draft.draft_token_ids[-1]
    budget.observe(
        SimpleNamespace(
            prefill_reqs=[],
            decode_reqs=group,
            decode_segments=segments,
            decode_token_ids=[[7], [5]],
        )
    )
    budget.begin_greedy(group[::-1])
    assert sum(hit for _, _, hit in budget.labels) == 1
    assert not budget.stats["nonsequential_hit"]

    # The copy competes for slots but cannot price the model lane out.
    mixed = replace(pending, lookups=([6, 7, 8, 9, 10, 11], [])).resolve()
    assert mixed.req_ids == ["a", "b"]
    assert sum(map(len, mixed.draft_token_ids)) == pending.budget

    budget.begin_greedy([("b", None), ("c", None)])
    assert not budget._primed and not budget.labels


def test_greedy_budget_uses_current_bids_even_with_saved_timings():
    budget = ForestBudget("test", cores=20)
    budget.begin_greedy([("a", None), ("b", None)])
    # Equal capacities must yield different budgets for weak and strong bids,
    # independent of both recorded costs and a cached offer.
    key = "forest/2/1"
    weak = [[8_000_000, 6_000_000] + [1] * 5] * 2
    strong = [[8_000_000] * 7] * 2
    caps = [7, 7]
    low = budget.choose_rows(key, weak, caps, 10, False)
    high = budget.choose_rows(key, strong, caps, 10, False)
    assert low < 10 < high <= sum(caps)
    budget.adaptive = True
    for n in range(1, sum(caps) + 1):
        bucket = f"{key}/{n}"
        budget.prior[bucket] = 1.0 / n
        budget.samples[bucket].extend([(1.0 / n, 0.0)] * 4)
        budget.context_cost.record(bucket, 1, 1.0)
        budget.context_cost.record(bucket, 2, 1.1)
    budget.prepare_prices(1, caps, 10, stochastic=False)
    assert budget.choose_rows(key, weak, caps, 10, False, contexts=(1, 2)) == low
    assert (
        budget.choose_rows(key, strong, caps, 10, False, contexts=(1000, 3000)) == high
    )
    assert budget.choose_rows(key, strong, [1, 0], 10, False) == 1


def test_prompt_copy_needs_target_confirmation_and_room():
    import mlx.core as mx

    from vllm_metal.v1.mtp_tree.forest import propose_prompt_copy
    from vllm_metal.v1.proposer import DraftEligibility

    tail = list(range(24))
    tokens = tail + [40, 50, 60, 70] + tail + [40]
    state = SimpleNamespace(generated_tokens=1, token_ids=tokens)
    ctx = SimpleNamespace(
        num_speculative_tokens=3,
        decode_reqs=[],
        prefill_result_modes=["final"],
        prefill_reqs=[SimpleNamespace(req_id="a")],
        request_states={"a": state},
    )
    worker = SimpleNamespace(
        depth=2,
        model=SimpleNamespace(nax=True, config={"sliding_window": 4}),
        _greedy=lambda _: True,
        _draft_length=lambda *_: cap,
        _controller=SimpleNamespace(
            draft_eligibility=lambda *_: DraftEligibility.ELIGIBLE
        ),
        slots={"a": (len(tokens) - 1, SimpleNamespace(shape=(1, 1, 4)))},
        greedy_budget=ForestBudget("test"),
    )
    with mx.stream(mx.cpu):
        cap = 2
        assert propose_prompt_copy(worker, ctx) is None
        cap = 3
        proposal = propose_prompt_copy(worker, ctx)
        assert proposal.lookups == ([50, 60, 70],)
        tokens[-1] = 41
        assert propose_prompt_copy(worker, ctx) is None
        tokens[-1] = 40
        tokens[:0] = tail
        assert propose_prompt_copy(worker, ctx) is None


def test_prefix_calibration_teaches_acceptance_but_not_cost():
    budget = ForestBudget("test")
    group = "forest/1/1"
    key = group + "/2"
    budget.stats["primed/" + key] = 2
    ctx = SimpleNamespace(
        prefill_reqs=[],
        decode_reqs=[("r", None)],
        decode_segments=[SimpleNamespace(draft_token_ids=[1, 2])],
        decode_token_ids=[[1]],
    )
    budget.lookup = [[1]]
    for checking in (True, True, True, False):
        budget.pending = (("r",), key, (2,), 0.0, None)
        budget.observe(ctx, checking_prefix=checking)
    assert len(budget.samples[key]) == 1
    assert budget.copy_hits == budget.copy_trials == 4

    # Greedy probes the other width, then returns to finish measuring.
    # Sampling needs the preferred prefix first, even with a cached offer.
    bids = [[1, 1]]
    budget.prepare_prices(1, [2], 2, stochastic=False)
    assert budget.choose_rows(group, bids, [2], 2, True) == 2
    assert budget.choose_rows(group, bids, [2], 2, False) == 1
    budget.samples[group + "/1"].extend([(0.01, 0.0)] * 4)
    assert budget.choose_rows(group, bids, [2], 2, False) == 2


def test_verification_prices_cover_interiors_without_interpolating_across_tiles():
    from vllm_metal.v1.mtp_tree.step_costs import (
        HistoryCost,
        probe_widths,
        row_intervals,
    )

    b = ForestBudget("test", cores=40, adaptive=True)
    caps = [4] * 8
    spans = row_intervals(8, sum(caps), 40, True)
    anchors = {n for pair in spans for n in pair}.union(probe_widths(spans, 8))
    assert 21 not in anchors
    for n in anchors:
        ms = 10 + n / 10 + (1 if n > 8 else 0)
        b.samples[f"forest/8/16/{n}"].extend([(ms, 0)] * 4)
    prices = b._prices("forest/8/16", 8, sum(caps), 8, False)
    assert set(prices) == set(range(1, 33))
    assert prices[8] == 10.8 and prices[9] == 11.9
    bids = [[9_000_000, 8_000_000, 7_000_000, 1] for _ in caps]
    bids[0][2] = bids[1][2] = bids[2][2] = 1
    assert b.choose_rows("forest/8/16", bids, caps, 8, False) == 21
    history = HistoryCost()
    history.record("a", 100, 1.0)
    history.record("b", 1000, 2.0)
    assert history.adjust("a", 1.0, 200) == 1.0
    history.record("a", 200, 1.1)
    assert history.adjust("a", 1.0, 200) > 1.0
    noisy = HistoryCost()
    noisy.record("b", 64000, 0.02)
    noisy.record("b", 64001, 0.04)
    assert 0.02 <= noisy.adjust("b", 0.02, 64002) < 0.020001


def test_projection_boundary_bid_excludes_unfunded_descendants():
    b = ForestBudget("test")
    # Six anchors. The request-local prefix may fund ten draws in one
    # fragment. The next measured width is thirteen, three draws away.
    for width, cost_ms in ((10, 10), (13, 11), (14, 13), (15, 14)):
        b.samples[f"auction/{width}"].extend([(cost_ms, 0)] * 4)
    caps = [3] * 6
    for descendant in (0, 6000000):
        bids = [[9000000, 8000000, 0] for _ in range(5)] + [
            [6000000, descendant, descendant]
        ]
        assert b.choose_rows("auction", bids, caps, 14, True) == 13
        bids[-1] = [2000000] * 3
        assert b.choose_rows("auction", bids, caps, 14, True) == 10
