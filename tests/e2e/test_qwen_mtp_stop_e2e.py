# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B MTP through HTTP request admission, output, and cancellation.

Run the slow tests with QWEN_MTP_TARGET and QWEN_MTP_DRAFTER set to matching
local checkpoint directories. The worker probe records tokens, scores and
state blocks before any scheduler or frontend stop handling.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest

from tools.check_parity import serving

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

pytestmark = pytest.mark.slow
LOGPROBS = (0, 5)
MAX_BLOCKS = 9
PROMPT_TOKENS = 2048
CANCEL_OUTPUT_LIMIT = 192


@dataclass
class Service:
    client: httpx.Client
    tokenizer: PreTrainedTokenizerBase

    def rpc(self, method):
        response = self.client.post("/collective_rpc", json={"method": method})
        response.raise_for_status()
        (result,) = response.json()["results"]
        return result

    def completion(self, prompt, width, *, stream=True, max_tokens=64, **sampling):
        return {
            "model": "qwen-mtp",
            "prompt": prompt,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "seed": 813,
            "logprobs": width,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "add_special_tokens": False,
            "ignore_eos": True,
            "max_tokens": max_tokens,
            "stream": stream,
            **sampling,
        }


@dataclass
class Completion:
    id: str
    ids: list[int]
    scores: list[dict[str, float]]
    finish: str
    stop: str | int | None
    text: str


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    target, drafter = (
        os.getenv(key) for key in ("QWEN_MTP_TARGET", "QWEN_MTP_DRAFTER")
    )
    if not target or not drafter:
        pytest.skip("set QWEN_MTP_TARGET and QWEN_MTP_DRAFTER to local checkpoints")
    for checkpoint in (target, drafter):
        assert (Path(checkpoint) / "config.json").is_file(), checkpoint

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    folder = tmp_path_factory.mktemp("qwen-mtp-server")
    with (
        serving(
            target,
            max_model_len=PROMPT_TOKENS + 256,
            max_num_seqs=1,
            gpu_memory_utilization=0.9,
            log_path=folder / "server.log",
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_METAL_BACKEND": "mlx",
                "VLLM_METAL_NATIVE_SAMPLING": "1",
                "VLLM_SERVER_DEV_MODE": "1",
            },
            additional_config=json.dumps({"qwen_mtp_drafter": drafter}),
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
            extra_args=[
                "--served-model-name",
                "qwen-mtp",
                "--no-async-scheduling",
                "--mamba-cache-mode",
                "none",
                "--mamba-ssm-cache-dtype",
                "float32",
                "--num-gpu-blocks-override",
                str(MAX_BLOCKS),
                "--kv-cache-memory-bytes",
                str(8 << 30),
                "--max-num-batched-tokens",
                str(PROMPT_TOKENS),
                "--logprobs-mode",
                "raw_logprobs",
                "--worker-extension-cls",
                "tests.e2e.qwen_mtp_stop_probe.QwenMTPStopProbe",
            ],
        ) as url,
        httpx.Client(
            base_url=url.removesuffix("/v1"), timeout=180, trust_env=False
        ) as client,
    ):
        server = Service(client, tokenizer)
        config = server.rpc("hybrid_verify_config")
        assert config["qwen_mtp"] and not config["async_scheduling"]
        assert (
            Path(config["native_path"])
            .resolve()
            .is_relative_to(Path(__file__).resolve().parents[2])
        )
        (folder / "startup.json").write_text(json.dumps(config), encoding="utf-8")
        server.rpc("start_stop_probe")
        yield server


def _events(response):
    response.raise_for_status()
    for line in response.iter_lines():
        if line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                return
            yield json.loads(data)
    pytest.fail("SSE stream ended without [DONE]")


def _choice_scores(choice):
    ids = choice.get("token_ids") or []
    score = choice.get("logprobs")
    if not ids or score is None:
        return ids, []
    names = [f"token_id:{token}" for token in ids]
    assert score["tokens"] == names
    for key in ("token_logprobs", "top_logprobs", "text_offset"):
        assert len(score[key]) == len(ids)
    for name, selected, alternatives in zip(
        names, score["token_logprobs"], score["top_logprobs"], strict=True
    ):
        assert alternatives[name] == selected
    return ids, score["top_logprobs"]


def _complete(server, body):
    ids, scores, text, finishes = [], [], [], []
    with server.client.stream("POST", "/v1/completions", json=body) as response:
        response.raise_for_status()
        events = _events(response) if body["stream"] else [json.loads(response.read())]
        request_ids = set()
        for event in events:
            assert "error" not in event, event
            request_ids.add(event["id"])
            for choice in event["choices"]:
                assert not finishes, "completion continued after its terminal event"
                step_ids, step_scores = _choice_scores(choice)
                ids.extend(step_ids)
                scores.extend(step_scores)
                text.append(choice["text"])
                if reason := choice["finish_reason"]:
                    finishes.append((reason, choice.get("stop_reason")))
    (request_id,) = request_ids
    (finish,) = finishes
    return Completion(request_id, ids, scores, *finish, "".join(text))


def _worker_frames(server, public_id, *, expect_drafts=True):
    snapshot = server.rpc("stop_probe_snapshot")
    (request_id,) = [
        rid for rid in snapshot["frames"] if rid.startswith(public_id + "-0")
    ]
    frames = snapshot["frames"][request_id]
    assert any(frame["draft_ids"] for frame in frames) == expect_drafts, (
        f"{request_id} did not follow the expected MTP route"
    )
    return request_id, frames, snapshot


def _verify_scores(ids, scores, frames):
    offered_ids = [token for step in frames for token in step["tokens"]]
    offered_scores = [row for step in frames for row in step["scores"]]
    assert ids == offered_ids[: len(ids)]
    assert len(scores) == len(ids)
    for row, expected in zip(scores, offered_scores[: len(ids)], strict=True):
        assert row == pytest.approx(expected, abs=2e-5, rel=0)


def _at_position(frames, position):
    for frame in frames:
        if position < len(frame["tokens"]):
            return frame, position
        position -= len(frame["tokens"])
    raise AssertionError("position was not emitted by the worker")


def _doc_prompt(server, doc):
    source = Path(__file__).parents[2] / "docs" / doc
    ids = server.tokenizer.encode(
        source.read_text(encoding="utf-8"), add_special_tokens=False
    )
    prompt = ids[:PROMPT_TOKENS]
    assert len(prompt) == PROMPT_TOKENS
    return prompt


def _evidence(tmp_path, **data):
    (tmp_path / "observed.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="module")
def eos_case(service):
    eos = service.tokenizer.eos_token_id
    for answer in (
        "The small red fox jumps over the lazy dog.",
        "This is the exact text to return, followed by nothing else.",
        "All four review checks have passed and the work is complete.",
        "OK",
    ):
        prompt = service.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"Copy this sentence exactly and finish.\n{answer}",
                }
            ],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        baseline = _complete(service, service.completion(prompt, 5, stream=False))
        _, frames, _ = _worker_frames(service, baseline.id)
        if eos in baseline.ids:
            offset = baseline.ids.index(eos)
            frame, _ = _at_position(frames, offset)
            if frame["draft_ids"] and len(frame["tokens"]) > 1:
                return prompt, baseline.ids[: offset + 1], eos
    pytest.fail("the reference prompts produced no natural EOS inside an MTP window")


@pytest.mark.parametrize("width", LOGPROBS)
def test_sampled_eos_finishes_with_aligned_scores(service, eos_case, width, tmp_path):
    prompt, expected, eos = eos_case
    result = _complete(service, service.completion(prompt, width, ignore_eos=False))
    request, frames, _ = _worker_frames(service, result.id)
    assert result.ids == expected and result.ids[-1] == eos
    assert result.finish == "stop" and result.stop is None
    last, index = _at_position(frames, len(result.ids) - 1)
    assert last["eos"] == eos and last["draft_ids"] and len(last["tokens"]) > 1
    _verify_scores(result.ids, result.scores, frames)
    _evidence(
        tmp_path,
        request=request,
        width=width,
        prompt_tokens=len(prompt),
        finish=result.finish,
        stop=result.stop,
        tokens=result.ids,
        hit_index=index,
        window=last,
    )


@pytest.fixture(scope="module")
def middle_of_window(service):
    prompt = _doc_prompt(service, "speculative_decoding.md")
    result = _complete(service, service.completion(prompt, 5, stream=False))
    _, frames, _ = _worker_frames(service, result.id)
    assert result.finish == "length"
    _verify_scores(result.ids, result.scores, frames)
    decoded = service.tokenizer.decode(result.ids, skip_special_tokens=True)
    for position, token in enumerate(result.ids):
        frame, index = _at_position(frames, position)
        if not frame["draft_ids"] or not 0 < index < len(frame["tokens"]) - 1:
            continue
        if token in result.ids[:position]:
            continue
        before = service.tokenizer.decode(
            result.ids[:position], skip_special_tokens=True
        )
        through = service.tokenizer.decode(
            result.ids[: position + 1], skip_special_tokens=True
        )
        suffix = through[len(before) :]
        # Match only the completion we are going to replay. The stop string
        # must first occur when this particular token becomes visible.
        if (
            through.startswith(before)
            and decoded.startswith(through)
            and suffix.strip()
            and suffix.isascii()
            and decoded.find(suffix) == len(before)
        ):
            return prompt, result.ids[: position + 1], token, suffix, before
    pytest.fail("no unique stop token inside a multi-token MTP window")


@pytest.mark.parametrize("width", LOGPROBS)
@pytest.mark.parametrize("kind", ("token", "string"))
def test_sampled_stop_inside_verify_window(
    service, middle_of_window, kind, width, tmp_path
):
    prompt, expected, token, stop, expected_text = middle_of_window
    limit = {"stop_token_ids": [token]} if kind == "token" else {"stop": [stop]}
    result = _complete(service, service.completion(prompt, width, **limit))
    request, frames, _ = _worker_frames(service, result.id)
    assert result.finish == "stop" and result.stop == (
        token if kind == "token" else stop
    )
    assert result.ids == expected and result.text == expected_text
    frame, index = _at_position(frames, len(expected) - 1)
    assert frame["draft_ids"] and 0 < index < len(frame["tokens"]) - 1
    _verify_scores(result.ids, result.scores, frames)
    _evidence(
        tmp_path,
        request=request,
        kind=kind,
        width=width,
        prompt_tokens=len(prompt),
        finish=result.finish,
        stop=result.stop,
        tokens=result.ids,
        hit_index=index,
        window=frame,
    )


def _slots(frames):
    return {slot for frame in frames for slot in frame["state_slots"]}


@pytest.mark.parametrize("width", LOGPROBS)
def test_stream_disconnect_releases_and_reuses_state_slot(service, width, tmp_path):
    replacement = _doc_prompt(service, "speculative_decoding.md")
    reference = _complete(
        service, service.completion(replacement, width, max_tokens=20)
    )
    _, frames, _ = _worker_frames(service, reference.id)
    _verify_scores(reference.ids, reference.scores, frames)
    assert reference.finish == "length"

    prompt = _doc_prompt(service, "configuration.md")
    body = service.completion(prompt, width, max_tokens=CANCEL_OUTPUT_LIMIT)
    received_ids, received_scores = [], []
    with service.client.stream("POST", "/v1/completions", json=body) as response:
        for event in _events(response):
            choice = event["choices"][0]
            assert choice["finish_reason"] is None
            ids, scores = _choice_scores(choice)
            received_ids.extend(ids)
            received_scores.extend(scores)
            if len(ids) > 1:
                aborted_id = event["id"]
                break
        else:
            pytest.fail("no speculative chunk reached the client before disconnect")

    # The next request drives scheduler cleanup even when the worker is idle.
    for _ in range(MAX_BLOCKS):
        followup = _complete(
            service, service.completion(replacement, width, max_tokens=20)
        )
        request, frames, snapshot = _worker_frames(service, followup.id)
        cancelled, abandoned, _ = _worker_frames(service, aborted_id)
        assert sum(len(step["tokens"]) for step in abandoned) < CANCEL_OUTPUT_LIMIT
        for key in ("request_states", "draft_states", "state_blocks"):
            assert cancelled not in snapshot[key], f"cancelled request retained {key}"
        last_delivered, _ = _at_position(abandoned, len(received_ids) - 1)
        assert last_delivered["draft_ids"] and len(last_delivered["tokens"]) > 1
        assert last_delivered["draft_bytes"] > 0
        _verify_scores(received_ids, received_scores, abandoned)
        assert followup.finish == "length" and followup.ids == reference.ids
        _verify_scores(followup.ids, followup.scores, frames)
        for actual, expected in zip(followup.scores, reference.scores, strict=True):
            assert actual == pytest.approx(expected, abs=2e-5, rel=0)
        if used_again := _slots(abandoned) & _slots(frames):
            # Confirm the last request also releases its charged draft cache.
            _complete(service, service.completion(replacement, width, max_tokens=1))
            clean = service.rpc("stop_probe_snapshot")
            assert request not in clean["draft_states"] and clean["draft_bytes"] == 0
            _evidence(
                tmp_path,
                width=width,
                cancelled=cancelled,
                replacement=request,
                cancelled_prompt_tokens=len(prompt),
                replacement_prompt_tokens=len(replacement),
                client_tokens=received_ids,
                client_scores=received_scores,
                cancelled_frames=abandoned,
                reused_state_blocks=sorted(used_again),
                replacement_finish=followup.finish,
                replacement_ids=followup.ids,
                remaining_draft_bytes=clean["draft_bytes"],
            )
            return
    pytest.fail(
        "the cancelled request's physical recurrent-state block was never reused"
    )


@pytest.fixture(scope="module")
def admission_prompt(service):
    return _doc_prompt(service, "configuration.md")


@pytest.mark.parametrize(
    ("min_p", "sampling"),
    [
        pytest.param(1e-5, {}, id="sampled-tolerance"),
        pytest.param(0.02, {"temperature": 0, "top_k": -1, "top_p": 1.0}, id="greedy"),
    ],
)
def test_sampling_admission_at_vllm_neutral_values(
    service, admission_prompt, min_p, sampling, tmp_path
):
    result = _complete(
        service,
        service.completion(
            admission_prompt,
            0,
            stream=False,
            max_tokens=16,
            min_p=min_p,
            logit_bias={},
            **sampling,
        ),
    )
    request, frames, _ = _worker_frames(service, result.id)
    assert result.finish == "length" and len(result.ids) == 16
    _verify_scores(result.ids, result.scores, frames)
    _evidence(
        tmp_path, request=request, min_p=min_p, finish=result.finish, frames=frames
    )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        pytest.param("min_p", 0.02, id="min-p"),
        pytest.param("logit_bias", {"16": 1.0}, id="logit-bias"),
    ],
)
def test_sampling_admission_rejects_unsupported_options(
    service, admission_prompt, parameter, value, tmp_path
):
    before = set(service.rpc("stop_probe_snapshot")["frames"])
    body = service.completion(
        admission_prompt, None, stream=False, max_tokens=12, **{parameter: value}
    )
    response = service.client.post("/v1/completions", json=body)
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert parameter in error["message"]
    assert "not yet supported with speculative decoding" in error["message"]
    assert set(service.rpc("stop_probe_snapshot")["frames"]) == before
    _evidence(tmp_path, parameter=parameter, status=response.status_code, error=error)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        pytest.param("frequency_penalty", 0.5, id="frequency"),
        pytest.param("presence_penalty", 0.5, id="presence"),
        pytest.param("repetition_penalty", 1.2, id="repetition"),
        pytest.param("allowed_token_ids", [16, 17], id="allowed-tokens"),
        pytest.param("bad_words", ["the"], id="bad-words"),
    ],
)
def test_sampling_admission_falls_back_for_history_processors(
    service, admission_prompt, parameter, value, tmp_path
):
    result = _complete(
        service,
        service.completion(
            admission_prompt, None, stream=False, max_tokens=12, **{parameter: value}
        ),
    )
    request, frames, _ = _worker_frames(service, result.id, expect_drafts=False)
    assert result.finish == "length" and len(result.ids) == 12
    assert [frame["tokens"] for frame in frames] == [[token] for token in result.ids]
    if parameter == "allowed_token_ids":
        assert set(result.ids) <= set(value)
    _evidence(tmp_path, request=request, parameter=parameter, frames=frames)


def test_sampling_admission_resumes_drafting_after_min_tokens(
    service, admission_prompt, tmp_path
):
    minimum = 6
    result = _complete(
        service,
        service.completion(
            admission_prompt, None, stream=False, max_tokens=20, min_tokens=minimum
        ),
    )
    request, frames, _ = _worker_frames(service, result.id)
    assert result.finish == "length" and len(result.ids) == 20
    assert [frame["tokens"] for frame in frames[:minimum]] == [
        [token] for token in result.ids[:minimum]
    ]
    assert not any(frame["draft_ids"] for frame in frames[:minimum])
    assert any(frame["draft_ids"] for frame in frames[minimum:])
    _evidence(tmp_path, request=request, minimum=minimum, frames=frames)


@pytest.mark.parametrize("greedy", [False, True], ids=["sampled", "greedy"])
def test_sampling_admission_structured_choice(
    service, admission_prompt, greedy, tmp_path
):
    choice = "ZX-17 means the blue lantern belongs under marker Q-941."
    sampling = {"temperature": 0, "top_k": -1, "top_p": 1.0} if greedy else {}
    result = _complete(
        service,
        service.completion(
            admission_prompt,
            None,
            stream=False,
            max_tokens=64,
            ignore_eos=False,
            stop=[choice],
            include_stop_str_in_output=True,
            structured_outputs={"choice": [choice]},
            **sampling,
        ),
    )
    assert result.text == choice
    assert result.finish == "stop" and result.stop == choice
    request, frames, _ = _worker_frames(service, result.id, expect_drafts=greedy)
    _evidence(
        tmp_path,
        request=request,
        greedy=greedy,
        finish=result.finish,
        tokens=result.ids,
        text=result.text,
        frames=frames,
    )
