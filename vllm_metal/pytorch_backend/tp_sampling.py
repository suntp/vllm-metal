# SPDX-License-Identifier: Apache-2.0
"""Single-authority ordinary sampling across MPS tensor-parallel workers."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from vllm.v1.worker.gpu.sample.output import SamplerOutput

# Transport codes rebuild each tensor's original dtype on followers.
_DTYPE_CODES = (torch.int64, torch.int32)


class TPSamplerAuthority:
    """Draw once on the output rank and commit identical tokens everywhere.

    MRv2 workers each run the ordinary sampler over their own request-state
    mirror. A request without an explicit seed derives its per-request seed
    from the worker-local RNG stream, so workers whose streams have drifted
    commit different tokens for the same step; greedy and explicitly seeded
    requests only match while every worker's draw count stays identical.

    The output rank samples with the runner's ordinary sampler and broadcasts
    the committed token ids plus the per-request sample counts (which mark
    intermediate prefill rows with no token) over the vLLM CPU group. Follower
    workers rebuild an equivalent output without drawing, so penalties and
    request state still advance from the same tokens in ``postprocess_sampled``.
    Scores and NaN counts stay output-rank only.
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
        if group.world_size == 1:
            return self._sampler(logits, input_batch)
        src = group.ranks[0]
        if group.rank_in_group != 0:
            header = torch.empty(4, dtype=torch.int64)
            dist.broadcast(header, src=src, group=group.cpu_group)
            rows, columns, tokens_code, counts_code = header.tolist()
            payload = torch.empty(rows * columns + 2 * rows, dtype=torch.int64)
            dist.broadcast(payload, src=src, group=group.cpu_group)
            tokens, counts = payload[: rows * columns], payload[rows * columns :]
            return SamplerOutput(
                sampled_token_ids=tokens.view(rows, columns).to(
                    device=logits.device, dtype=_DTYPE_CODES[tokens_code]
                ),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=counts[:rows].to(
                    device=logits.device, dtype=_DTYPE_CODES[counts_code]
                ),
                num_rejected=counts[rows:].to(
                    device=logits.device, dtype=_DTYPE_CODES[counts_code]
                ),
            )
        output = self._sampler(logits, input_batch)
        tokens = output.sampled_token_ids
        if (
            tokens.ndim != 2
            or tokens.shape[0] != output.num_sampled.shape[0]
            or tokens.dtype not in _DTYPE_CODES
            or output.num_sampled.dtype not in _DTYPE_CODES
            or output.num_rejected.dtype not in _DTYPE_CODES
        ):
            raise ValueError(
                "Unexpected ordinary sampler output layout for TP broadcast: "
                f"tokens {tuple(tokens.shape)}/{tokens.dtype}, counts "
                f"{output.num_sampled.dtype}/{output.num_rejected.dtype}"
            )
        header = torch.tensor(
            [
                *tokens.shape,
                _DTYPE_CODES.index(tokens.dtype),
                _DTYPE_CODES.index(output.num_sampled.dtype),
            ],
            dtype=torch.int64,
        )
        dist.broadcast(header, src=src, group=group.cpu_group)
        payload = torch.cat(
            [
                tokens.reshape(-1).to(torch.int64),
                output.num_sampled.to(torch.int64),
                output.num_rejected.to(torch.int64),
            ]
        ).cpu()
        dist.broadcast(payload, src=src, group=group.cpu_group)
        return output
