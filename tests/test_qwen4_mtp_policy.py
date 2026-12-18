# SPDX-License-Identifier: Apache-2.0
from vllm_metal.v1.qwen4_mtp_policy import BatchDepth, SuffixHistory


def test_copy_is_bounded_and_does_not_overlap_the_matching_suffix():
    phrase = list(range(12))
    history = phrase + [123, 456, 789] + phrase
    lookup = SuffixHistory()
    assert not lookup.propose(history[:-1], 2, 1)
    assert lookup.propose(history, 2, 1) == [123, 456]
    assert SuffixHistory().propose(history, 15, 1) == [123, 456, 789]
    assert not SuffixHistory().propose(history, 1, 1)
    assert not SuffixHistory().propose(phrase + phrase, 7, 1)


def test_mtp_uses_committed_rate_and_reprobes_after_parking():
    policy = BatchDepth()
    now, k = 0.0, 0
    for i in range(112):
        now += (1.0, 1.5, 2.5)[k]
        emitted = 1 if i < 80 else k + 1
        k = policy.choose(("r",), 7, (k,), emitted, now)
        if i == 32:
            assert k == 0 and policy.remaining
    assert k == 1 and policy.remaining
    for _ in range(80):
        now += 1.5
        assert policy.choose(("r",), 7, (1,), 2, now) == 1
    assert policy.choose(("new",), 1, (0,), 1, now + 2) == 0
    assert not any(policy.costs.values())


def test_fixed_lookups_preserve_the_configured_depth_without_probing():
    policy = BatchDepth(adaptive=False)
    assert policy.choose(("a", "b"), 3, (0, 0), 2, 1.0) == 3
    phrase = list(range(12))
    history = phrase + [42, 43] + phrase
    live = SuffixHistory()
    assert live.propose(history, 2, 1) == [42, 43]
    policy.histories.update(a=live, b=SuffixHistory())
    assert policy.choose(("a",), 2, (1,), 1, 2.0) == 2
    assert policy.histories == {"a": live}
    assert live.length == len(history) and not live.cursor
    assert live.propose(history + [7, 8] + phrase, 2, 1) == [7, 8]
    policy.interrupt()
    assert not policy.histories
    assert not policy.costs
    policy = BatchDepth(adaptive=False, depth_limit=1)
    assert policy.choose(("a",), 15, (1,), 2, 1.0) == 1


def test_corpus_scopes_and_evicts_whole_outputs_without_losing_newer_matches():
    from vllm_metal.v1.qwen4_mtp_policy import OutputCorpus

    corpus = OutputCorpus(30)
    prefix = list(range(12))
    corpus.add("one", prefix + [13, 14, 15])
    assert not corpus.propose("two", prefix, 2)
    assert corpus.propose("one", prefix, 2) == [13, 14]
    corpus.add("one", prefix + [16, 17, 18])
    corpus.add("two", prefix + [19, 20, 21])
    assert corpus.propose("one", prefix, 3) == [16, 17, 18]
    assert not corpus.propose("one", prefix[1:] + [13], 2)
    limited = OutputCorpus(100, max_requests=1)
    limited.add("one", prefix + [13, 14])
    limited.add("two", prefix + [15, 16])
    assert not limited.propose("one", prefix, 2)
    assert limited.propose("two", prefix, 2) == [15, 16]
    corpus.clear()
    assert not corpus.propose("two", prefix, 3)


def test_budget_prices_verified_prefixes_and_resets_on_batch_change():
    from vllm_metal.v1.qwen4_mtp_policy import VerificationBudget

    budget = VerificationBudget()
    ids, sources = ("a", "b"), ("own", "corpus")
    budget.batch, budget.sources = ids, sources
    budget.costs = {(1, 1): [1.0] * 3, (4, 4): [4.0] * 3}
    for j in range(4):
        budget.stats["a", "own", j] = (100, 100)
    budget.stats["b", "corpus", 0] = (0, 100)
    # B's first position is unlikely. The budget of two goes entirely to A.
    assert budget.plan(ids, sources, (4, 4), (0, 0), (1, 1), 1.0) == (2, 0)
    budget.plan(ids, sources, (4, 4), (2, 0), (1, 1), 2.0)
    assert budget.stats["a", "own", 0] == (100, 101)
    assert budget.stats["a", "own", 1] == (100, 100)
    # At equal total rows, the measured ragged batch costs more than
    # either endpoint's predicted cost. Select the next best prefix.
    budget.costs[(2, 0)] = [9.0] * 3
    assert budget.plan(ids, sources, (4, 4), (0, 0), (1, 1), 3.0) == (3, 0)
    assert budget.plan(("b",), ("mtp",), (2,), (0,), (1,), 3.0) == (1,)
    assert not budget.stats and not budget.costs


def test_adaptive_probe_needs_evidence_and_leaves_good_copies_intact():
    from vllm_metal.v1.qwen4_mtp_policy import VerificationBudget

    budget = VerificationBudget()
    for step in range(10):
        assert budget.plan(("a",), ("own",), (15,), (15,), (16,), step) == (15,)
    # The five triggering steps do not count toward the prior evidence.
    for step in range(11):
        assert budget.plan(("a",), ("mtp",), (2,), (1,), (2,), 10 + step) == (1,)
    assert budget.plan(("a",), ("mtp",), (2,), (1,), (2,), 21) == (2,)
    assert budget.plan(("a",), ("mtp",), (1,), (2,), (3,), 22) == (1,)

    # One lucky run after mixed outcomes should not switch depth.
    for step, count in enumerate([1, 2, 1, 2, 1, 2, 2, 2, 2, 2]):
        assert budget.plan(("b",), ("mtp",), (2,), (1,), (count,), 30 + step) == (1,)
    assert budget.alternative is None


def test_startup_copy_requires_a_unique_prompt_source():
    history = list(range(32)) + list(range(7))
    lookup = SuffixHistory()
    assert lookup.startup_match(history, 7, 15) == 7
    assert lookup.startup_match(history + [7], 8, 15) == 8
    assert not lookup.startup_match(history, 7, 1)
    assert not lookup.startup_match(history + history, 7, 15)
    assert not lookup.startup_match(history, 5, 15)
