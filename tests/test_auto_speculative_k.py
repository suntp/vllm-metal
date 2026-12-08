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


def test_async_budget_controls_real_placeholders_and_fences_transitions(monkeypatch):
    from types import SimpleNamespace

    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_metal.v1 import auto_k_scheduler as auto

    # Leave the upstream async placeholder reservation intact. Stub allocation
    # and completion so that each sample is exactly one emitted token.
    now = 0.0
    monkeypatch.setattr(auto, "perf_counter", lambda: now)
    monkeypatch.setattr(AsyncScheduler, "__init__", lambda self: None)
    monkeypatch.setattr(AsyncScheduler, "dynamic_sd_lookup", [0, 1], raising=False)
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, output: None)
    emitted = SimpleNamespace(request_id="a", new_token_ids=[7], finished=False)
    monkeypatch.setattr(
        AsyncScheduler,
        "update_from_output",
        lambda *args: {0: SimpleNamespace(outputs=[emitted])},
    )
    scheduler = auto.AutoKAsyncScheduler()
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.current_step = scheduler.decode_stagger = 1
    request = SimpleNamespace(
        num_computed_tokens=2060,
        num_prompt_tokens=2048,
        num_output_tokens=12,
        num_output_placeholders=0,
        sampling_params=SamplingParams(temperature=0),
        spec_token_ids=[-1],
        is_prefill_chunk=False,
        use_structured_output=False,
    )
    scheduler.requests = {"a": request}
    issued = []
    pending = None
    for _ in range(65):
        step = SchedulerOutput.make_empty()
        step.num_spec_tokens_to_schedule = 1
        step.num_scheduled_tokens = {"a": 1 + len(request.spec_token_ids)}
        if request.spec_token_ids:
            step.scheduled_spec_decode_tokens = {"a": request.spec_token_ids}
        scheduler._update_after_schedule(step)
        issued.append(step.num_spec_tokens_to_schedule)
        assert request.spec_token_ids == [-1] * issued[-1]
        if pending is not None:
            now += 2 if pending.scheduled_spec_decode_tokens else 1
            scheduler.update_from_output(pending, None)
        pending = step
    assert issued[0] == 1 and issued[-10:] == [0] * 10
    assert 1 in issued[issued.index(0) + 1 :]
    step = SchedulerOutput.make_empty()
    step.num_scheduled_tokens = {"a": 1}
    step.num_spec_tokens_to_schedule = 1
    step.finished_req_ids = {"retired"}
    scheduler._update_after_schedule(step)
    assert request.spec_token_ids == [-1]
