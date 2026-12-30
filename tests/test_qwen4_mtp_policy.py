# SPDX-License-Identifier: Apache-2.0
from vllm_metal.v1.qwen4_mtp_policy import BatchDepth, SuffixHistory, VerificationBudget


def test_copy_is_bounded_and_does_not_overlap_the_matching_suffix():
    phrase = list(range(12))
    history = phrase + [123, 456, 789] + phrase
    lookup = SuffixHistory()
    assert not lookup.propose(history[:-1], 2, 1)
    assert lookup.propose(history, 2, 1) == [123, 456]
    assert SuffixHistory().propose(history, 15, 1) == [123, 456, 789]
    assert not SuffixHistory().propose(history, 1, 1)
    assert not SuffixHistory().propose(phrase + phrase, 7, 1)


def test_verification_reprobes_after_parking():
    budget = VerificationBudget()
    args = ("r",), ("mtp",), (2,)
    width = (1,)
    now = 0.0
    for step in range(80):
        now += 1 + width[0]
        width = budget.plan(*args, width, (1,), now)
        if step == 24:
            assert width == (0,)
    assert width == (1,)


def test_fixed_lookups_preserve_the_configured_depth_without_probing():
    policy = BatchDepth(15, scheduled=True, per_row=True)
    assert policy.begin(("a", "b"), 3) == 3
    phrase = list(range(12))
    history = phrase + [42, 43] + phrase
    live = SuffixHistory()
    assert live.propose(history, 2, 1) == [42, 43]
    policy.histories.update(a=live, b=SuffixHistory())
    assert policy.begin(("a",), 2) == 2
    assert policy.histories == {"a": live}
    assert live.length == len(history) and not live.cursor
    assert live.propose(history + [7, 8] + phrase, 2, 1) == [7, 8]
    policy.interrupt()
    assert not policy.histories
    assert policy.verification is None and policy.copy_limit == 15
    policy = BatchDepth(15, scheduled=False, per_row=False)
    assert policy.begin(("a",), 15) == 1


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


def test_deeper_probe_only_credits_added_slots():
    # Two lanes emit three tokens per unit time. Deepening one can add
    # one token, even if the other lane continues to reject every draft.
    args = ("hit", "miss"), ("mtp", "mtp"), (2, 2)
    for elapsed, expected in ((1.5, (1, 1)), (1.1, (2, 1))):
        budget = VerificationBudget()
        width = (1, 1)
        for step in range(12):
            width = budget.plan(*args, width, (2, 1), step)
        assert width == (2, 1)
        assert budget.plan(*args, width, (3, 1), step + elapsed) == expected


def test_startup_copy_requires_a_unique_prompt_source():
    history = list(range(32)) + list(range(7))
    lookup = SuffixHistory()
    assert lookup.startup_match(history, 7, 15) == 7
    assert lookup.startup_match(history + [7], 8, 15) == 8
    assert not lookup.startup_match(history, 7, 1)
    assert not lookup.startup_match(history + history, 7, 15)
    assert not lookup.startup_match(history, 5, 15)


def test_mixed_budget_protects_mtp_and_learns_a_copy_prefix():
    budget = VerificationBudget()
    args = ("copy", "peer"), ("own", "mtp"), (15, 2)
    assert budget.plan(*args, (0, 0), (1, 1), 0) == (8, 1)
    assert budget.plan(*args, (8, 1), (9, 2), 1) == (15, 1)
    assert budget.plan(*args, (15, 1), (4, 1), 2) == (4, 1)


def test_mixed_budget_prices_copy_against_compact_verification():
    # Both choices accept every draft. An extra token per step only pays
    # when the wider batch runs fast enough, even with an inactive peer.
    for cost, expected in ((2.0, (1, 1, 0)), (1.1, (2, 1, 0))):
        budget = VerificationBudget()
        args = ("copy", "mtp", "clipped"), ("own", "mtp", "mtp"), (2, 2, 0)
        widths = (0, 0, 0)
        now = 0.0
        for step in range(10):
            now += cost if widths[0] == 2 else 1.0
            emitted = tuple(k + 1 for k in widths)
            widths = budget.plan(*args, widths, emitted, now)
            if step < 3:
                assert widths == (1, 1, 0)
            elif step == 3:
                assert widths == (2, 1, 0)
        assert widths == expected

    # One stalled compact step makes the wider window look faster on
    # average, even though its steady throughput is lower.
    budget = VerificationBudget()
    widths = (0, 0, 0)
    for now in (0.0, 1.0, 2.0, 6.0, 7.5, 9.0, 10.5):
        widths = budget.plan(*args, widths, tuple(k + 1 for k in widths), now)
    assert widths == (1, 1, 0)


def test_price_an_extra_draft_without_requiring_peer_acceptance():
    budget = VerificationBudget()
    args = ("a", "b"), ("mtp", "mtp"), (2, 2)
    widths = (1, 1)
    for step in range(12):
        widths = budget.plan(*args, widths, (2, 1 + step % 2), step)
    assert widths == (2, 1)
    # Even perfect acceptance cannot pay for the doubled step time.
    widths = budget.plan(*args, widths, (3, 2), 13)
    assert widths == (1, 1)
