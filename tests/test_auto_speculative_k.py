# SPDX-License-Identifier: Apache-2.0
"""Exercise the engine-local draft budget without loading a model."""

from vllm_metal.v1.auto_speculative_k import AutoSpeculativeK


def _run(policy, seconds_by_k, *, steps=96, requests=("a", "b"), limit=3):
    choices = []
    for _ in range(steps):
        k = policy.choose(limit, requests, 7000)
        choices.append(k)
        policy.record(8, seconds_by_k[k])
    return choices


def test_learns_a_smaller_budget_and_scopes_it_to_the_measured_batch():
    policy = AutoSpeculativeK()
    choices = _run(policy, [2, 1, 1.25, 1.75])
    assert set(choices) == {0, 1, 2, 3}
    assert choices[-10:] == [1] * 10

    assert policy.choose(3, ("c", "d"), 7500) == 1
    assert policy.choose(3, ("c", "d"), 9000) == 3
    assert policy.choose(3, ("c",), 7500) == 3
    assert policy.choose(0, ("c", "d"), 7500) == 0


def test_interruptions_cannot_train_a_budget_from_transition_steps():
    policy = AutoSpeculativeK()
    for _ in range(100):
        assert _run(policy, [1, 1, 1, 1], steps=3) == [3, 3, 3]
        policy.interrupt()


def test_retains_configured_budget_when_gain_does_not_repeat():
    policy = AutoSpeculativeK()
    one_calls = 0
    choices = []
    for _ in range(96):
        k = policy.choose(3, ("a",), 5000)
        choices.append(k)
        one_calls += k == 1
        seconds = 1 if k == 3 else 1.3
        if k == 1 and one_calls < 10:
            seconds = 0.6
        policy.record(4, seconds)
    assert 1 in choices
    assert choices[-10:] == [3] * 10
