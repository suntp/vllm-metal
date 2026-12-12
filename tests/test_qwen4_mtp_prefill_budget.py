# SPDX-License-Identifier: Apache-2.0
"""Keep all draft cache ingestion while pausing speculative reservations."""

from dataclasses import dataclass

from vllm_metal.v1.qwen_mtp_proposer import Qwen4MTPProposer, QwenMTPProposer


def test_qwen4_mtp_preserves_ingestion_and_only_pauses_for_prefill(monkeypatch):
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_LOCKSTEP", "1")

    @dataclass(frozen=True)
    class Context:
        prefill_reqs: tuple
        num_speculative_tokens: int = 1
        num_decode_segments: int = 1

    observed = []

    def ingest(self, ctx):
        observed.append(ctx)

    monkeypatch.setattr(QwenMTPProposer, "_propose", ingest)
    proposer = object.__new__(Qwen4MTPProposer)
    proposer._states = {}
    mixed = Context((object(),))
    pure_decode = Context(())
    proposer._propose(mixed)
    proposer._propose(pure_decode)
    two_drafts = Context((object(),), num_speculative_tokens=2)
    proposer._propose(two_drafts)
    assert observed[0].prefill_reqs is mixed.prefill_reqs
    assert observed[0].num_speculative_tokens == 0
    assert observed[1] is pure_decode
    assert observed[2] is two_drafts


def test_qwen4_common_prefix_pauses_for_unable_peer_but_not_finished_peer(monkeypatch):
    from types import SimpleNamespace

    from vllm_metal.v1.proposer import DraftEligibility

    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_LOCKSTEP", "1")
    monkeypatch.setenv("VLLM_METAL_QWEN4_MTP_COMMIT", "common_prefix")
    proposer = object.__new__(Qwen4MTPProposer)
    proposer._controller = SimpleNamespace(draft_eligibility=lambda state, _: state)
    seeds = [(SimpleNamespace(req_id="a"), None, 1)]
    for reason in DraftEligibility:
        ctx = SimpleNamespace(
            decode_reqs=[("a", DraftEligibility.ELIGIBLE), ("b", reason)],
            decode_token_ids=[[1], [2]],
        )
        assert proposer._can_issue_batch(ctx, seeds) == (
            reason is DraftEligibility.FINISHED
        )
