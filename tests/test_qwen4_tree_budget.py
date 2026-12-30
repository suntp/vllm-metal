# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_metal.v1.mtp_tree import cost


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
