# SPDX-License-Identifier: Apache-2.0
"""Recompute committed Qwen4 outputs with the ordinary decode path."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

import mlx.core as mx
from vllm import envs as vllm_envs

from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.sampling_policy import is_greedy_temperature
from vllm_metal.v1.spec_decode import PagedDecodeSegment

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.v1.model_runner import (
        MetalModelRunner,
        PrefillRequest,
        RequestState,
        _ExecutionBatch,
        _PagedForwardState,
    )


def independent_greedy_tails(prompts: Collection[PrefillRequest]) -> bool:
    """Keep projection geometry local to each completed cached prompt."""
    if len(prompts) < 2 or not vllm_envs.VLLM_BATCH_INVARIANT:
        return False
    return all(
        p.start_pos > 0
        and p.prompt_len is not None
        and p.sampling_params is not None
        and is_greedy_temperature(p.sampling_params)
        for p in prompts
    )


class AlignedReplayState:
    """Use each scheduler step's writable slots for all of its replay forwards."""

    def __init__(self, prefill_reqs: list[PrefillRequest]) -> None:
        self._scheduled_positions = {
            pr.req_id: (pr.start_pos, len(pr.token_ids)) for pr in prefill_reqs
        }
        self._slots: dict[str, tuple[int, ...]] = {}

    def populate(
        self,
        runtime: HybridPagedAttentionRuntime,
        ctx: PagedAttentionContext,
        req_ids: list[str],
        block_ids: list[list[list[int]]],
        positions: list[tuple[int, int]],
    ) -> None:
        # Once its state has been prepared, a replay runs one request at a time.
        # Intermediate blocks in the scheduler table may be null placeholders.
        if len(req_ids) == 1 and (slots := self._slots.get(req_ids[0])) is not None:
            runtime.state_manager.apply_pending_states()
            ctx.state_group_slot_mappings = tuple([slot] for slot in slots)
            return

        runtime.populate_step_context(
            req_ids=req_ids,
            ctx=ctx,
            state_block_ids=block_ids,
            step_positions=[
                self._scheduled_positions.get(req_id, position)
                for req_id, position in zip(req_ids, positions, strict=True)
            ],
        )
        mappings = ctx.state_group_slot_mappings
        assert mappings is not None
        for row, req_id in enumerate(req_ids):
            if req_id in self._scheduled_positions:
                self._slots[req_id] = tuple(group[row] for group in mappings)


def forward_prompt_parts(
    runner: MetalModelRunner,
    batch: _ExecutionBatch,
    prefill_reqs: list[PrefillRequest],
    decode_reqs: list[tuple[str, RequestState]],
    scheduler_output: SchedulerOutput,
) -> _PagedForwardState:
    """Apply page updates once. Verification must own the last pending state."""
    groups = (prefill_reqs,) if decode_reqs else ([req] for req in prefill_reqs)
    prompts = [
        runner._forward_paged(
            batch,
            group,
            [],
            scheduler_output,
            split_mixed=True,
            apply_block_updates=i == 0,
        )
        for i, group in enumerate(groups)
    ]
    if not decode_reqs:
        return prompts[0].with_prompt_suffix(*prompts[1:])
    decode = runner._forward_paged(
        batch,
        [],
        decode_reqs,
        scheduler_output,
        split_mixed=True,
        apply_block_updates=False,
    )
    return decode.with_prompt_suffix(*prompts)


def forward_qwen4_replay(
    runner: MetalModelRunner,
    batch: _ExecutionBatch,
    prefill_reqs: list[PrefillRequest],
    decode_reqs: list[tuple[str, RequestState]],
    scheduler_output: SchedulerOutput,
) -> _PagedForwardState | None:
    """Use prefill for the prompt and one decode row per committed output."""
    prompt_rows: list[PrefillRequest] = []
    replay_rows: list[tuple[PrefillRequest, int]] = []
    for pr in prefill_reqs:
        state = runner._request_states[pr.req_id]
        prompt_tokens = max(0, state.prompt_len - pr.start_pos)
        if prompt_tokens >= len(pr.token_ids):
            prompt_rows.append(pr)
            continue
        replay_rows.append((pr, prompt_tokens))
        if prompt_tokens:
            prompt_rows.append(
                pr._replace(token_ids=pr.token_ids[:prompt_tokens], prompt_len=None)
            )
    if not replay_rows:
        return None

    runtime = runner._paged_attention_runtime
    aligned_state = (
        AlignedReplayState([pr for pr, _ in replay_rows])
        if isinstance(runtime, HybridPagedAttentionRuntime)
        and runtime.state_checkpoint_stride is not None
        else None
    )

    regular = None
    if decode_reqs or prompt_rows:
        runner._lora.prepare_step(runner._paged_lora_routing(decode_reqs, prompt_rows))
        regular = runner._forward_paged(
            batch,
            prompt_rows,
            decode_reqs,
            scheduler_output,
            aligned_replay=aligned_state,
        )

    last_forward = regular
    replay_logits: dict[str, mx.array] = {}
    for pr, prompt_tokens in replay_rows:
        state = runner._request_states[pr.req_id]
        if state.qsa_mrope is not None:
            state.qsa_mrope.finish_prefill(state.prompt_len)
            state.mrope_position_delta = state.qsa_mrope.delta
        block_ids = tuple(tuple(group) for group in pr.block_ids)
        runner._lora.prepare_step([(pr.lora_id, 1)])
        for offset in range(prompt_tokens, len(pr.token_ids)):
            segment = PagedDecodeSegment(
                req_id=pr.req_id,
                input_token_ids=(pr.token_ids[offset],),
                start_row=0,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=pr.start_pos + offset,
                block_ids=block_ids,
            )
            last_forward = runner._forward_paged(
                batch,
                [],
                [(pr.req_id, state)],
                scheduler_output,
                replay_segment=segment,
                aligned_replay=aligned_state,
                skip_logits=offset < len(pr.token_ids) - 1,
                apply_block_updates=last_forward is None,
            )
        assert last_forward is not None and last_forward.logits is not None
        replay_logits[pr.req_id] = last_forward.logits

    # Keep the scheduler's original prefill entries. The sampler advances
    # their cursor once and samples only the original final chunks.
    assert last_forward is not None
    return _assemble_forward(
        regular, last_forward, prefill_reqs, decode_reqs, replay_logits
    )


def _assemble_forward(
    regular: _PagedForwardState | None,
    last_replay: _PagedForwardState,
    prefill_reqs: list[PrefillRequest],
    decode_reqs: list[tuple[str, RequestState]],
    replay_logits: dict[str, mx.array],
) -> _PagedForwardState:
    num_decode = len(decode_reqs)
    cu_seqlens = [0]
    logits_cu_seqlens = [0]
    per_request = dict(replay_logits)
    logits_parts: list[mx.array] = []
    if regular is not None:
        cu_seqlens = regular.cu_seqlens[: num_decode + 1]
        logits_cu_seqlens = regular.logits_cu_seqlens[: num_decode + 1]
        if regular.logits is not None:
            if num_decode:
                logits_parts.append(regular.logits[:, : logits_cu_seqlens[-1]])
            for index, pr in enumerate(regular.prefill_reqs, num_decode):
                if pr.req_id not in per_request:
                    start, end = regular.logits_cu_seqlens[index : index + 2]
                    per_request[pr.req_id] = regular.logits[:, start:end]

    for pr in prefill_reqs:
        rows = per_request.get(pr.req_id)
        if rows is None:
            # A logit-free intermediate prefill contributes no sampled row,
            # but still needs its original position in the request batch.
            assert pr.prompt_len is None
            rows = mx.zeros_like(next(iter(replay_logits.values())))
        logits_parts.append(rows)
        cu_seqlens.append(cu_seqlens[-1] + len(pr.token_ids))
        logits_cu_seqlens.append(logits_cu_seqlens[-1] + rows.shape[1])

    return last_replay._replace(
        prefill_reqs=prefill_reqs,
        decode_reqs=decode_reqs,
        logits=logits_parts[0]
        if len(logits_parts) == 1
        else mx.concatenate(logits_parts, axis=1),
        cu_seqlens=cu_seqlens,
        logits_cu_seqlens=logits_cu_seqlens,
        decode_segments=regular.decode_segments if regular is not None else (),
        num_decode_tokens=regular.num_decode_tokens if regular is not None else 0,
        mm_prefill_deltas=regular.mm_prefill_deltas if regular is not None else {},
        intermediate_only=(
            not decode_reqs and all(pr.prompt_len is None for pr in prefill_reqs)
        ),
    )
