# SPDX-License-Identifier: Apache-2.0
"""Single-authority ordinary sampling across MPS tensor-parallel workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_metal.distributed.sampling_status import (
    raise_if_sample_failed,
    reporting_sample_failure,
)

if TYPE_CHECKING:
    from vllm_metal.pytorch_backend.distributed import MPSDeviceCommunicator


class TPSamplerAuthority:
    """Draw once on the output rank and commit identical tokens everywhere.

    MRv2 workers each run the ordinary sampler over their own request-state
    mirror. Greedy draws read no RNG and explicitly seeded requests use their
    request seed and logical position, but a request without an explicit seed
    takes a seed assigned from the worker-local RNG stream, so workers whose
    streams have drifted assign different seeds and commit different tokens
    for the same step.

    The output rank samples with the runner's ordinary sampler and broadcasts
    the committed token ids plus the per-request sample counts (which mark
    intermediate prefill rows with no token) over the bound JACCL group. Follower
    workers rebuild an equivalent output without drawing, so penalties and
    request state still advance from the same tokens in ``postprocess_sampled``.
    Scores and NaN counts stay output-rank only.

    The admitted ordinary-sampling ABI is fixed: ``sampled_token_ids`` is
    ``[num_reqs, 1]`` int64 and both counts are ``[num_reqs]`` int32, with
    every rank owning the same global batch. The broadcast is those three rows
    flattened. Followers wait in it, so an output rank that fails to sample or
    to validate its output still meets it once, marking the failure with ``-1``
    in the last cell (the last request's ``num_rejected``, never negative), and
    each follower then raises instead of committing tokens.
    """

    def __init__(self, sampler: Any) -> None:
        self._sampler = sampler

    def __getattr__(self, name: str) -> Any:
        # Forward runner-facing sampler state (penalties_state,
        # sampling_states, compute_nans, get_logprobs_dims).
        return getattr(self._sampler, name)

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> SamplerOutput:
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        communicator = cast("MPSDeviceCommunicator", group.device_communicator)
        src = group.ranks[0]
        rows = input_batch.num_reqs
        # The last cell is the last request's num_rejected, never negative in the
        # ordinary path; a failed exchange puts -1 there. Without request rows
        # both ranks still exchange that one cell.
        size = 3 * rows or 1
        if group.rank_in_group != 0:
            payload = torch.empty(size, dtype=torch.int64, device="cpu")
            payload = communicator.broadcast_sample_payload(payload)
            raise_if_sample_failed(payload, src=src)
            payload = payload[: 3 * rows].to(logits.device)
            tokens, counts = payload[:rows], payload[rows:]
            return SamplerOutput(
                sampled_token_ids=tokens.view(rows, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=counts[:rows].to(torch.int32),
                num_rejected=counts[rows:].to(torch.int32),
            )
        try:
            output = self._sampler(logits, input_batch)
            tokens = output.sampled_token_ids
            if (
                tuple(tokens.shape) != (rows, 1)
                or tokens.dtype != torch.int64
                or output.num_sampled.dtype != torch.int32
                or tuple(output.num_sampled.shape) != (rows,)
                or output.num_rejected.dtype != torch.int32
                or tuple(output.num_rejected.shape) != (rows,)
            ):
                raise ValueError(
                    "Unexpected ordinary sampler output layout for TP broadcast: "
                    f"tokens {tuple(tokens.shape)}/{tokens.dtype}, counts "
                    f"{output.num_sampled.dtype}/{output.num_rejected.dtype}"
                )
            payload = torch.cat(
                [
                    tokens.reshape(-1),
                    output.num_sampled.to(torch.int64),
                    output.num_rejected.to(torch.int64),
                ]
            ).to("cpu")
            if rows:
                sampled, rejected = payload[rows:].numpy().reshape(2, rows)
                if sampled.min() < 0 or sampled.max() > 1 or rejected.any():
                    raise ValueError(
                        "Unexpected ordinary sampler counts: expected zero or one "
                        "sample and zero rejections per request"
                    )
            else:
                payload = torch.zeros(1, dtype=torch.int64, device="cpu")
        except Exception:
            # Followers already wait in this broadcast.
            with reporting_sample_failure():
                payload = torch.full((size,), -1, dtype=torch.int64, device="cpu")
                communicator.broadcast_sample_payload(payload)
            raise
        communicator.broadcast_sample_payload(payload)
        return output
