# SPDX-License-Identifier: Apache-2.0
"""Worker extension for the loopback hybrid verify diagnostic."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from tools.continuation_audit import score_token
from tools.speculative_parity import emitted_target_rows
from vllm_metal import envs
from vllm_metal.metal import get_ops
from vllm_metal.v1.qwen_mtp_proposer import QwenMTPProposer


def _measure(function, *args, **kwargs):
    # A host timer around lazy MLX calls alone measures graph construction.
    mx.synchronize()
    start = perf_counter_ns()
    result = function(*args, **kwargs)
    mx.synchronize()
    return result, (perf_counter_ns() - start) / 1e6


class HybridVerifyProbe:
    """Install probes only between explicit RPCs on an idle synchronous worker."""

    def hybrid_verify_config(self):
        runner = self.model_runner
        native = Path(get_ops().__file__)
        return {
            "device": mx.device_info(),
            "native_path": str(native),
            "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
            "executor": runner.vllm_config.parallel_config.distributed_executor_backend,
            "decode_pipeline_enabled": envs.VLLM_METAL_DECODE_PIPELINE,
            "async_scheduling": runner.use_async_scheduling,
            "qwen_mtp": isinstance(runner._drafter, QwenMTPProposer),
            "max_model_len": runner.model_config.max_model_len,
            "max_num_seqs": runner.scheduler_config.max_num_seqs,
            "prefix_caching": runner.cache_config.enable_prefix_caching,
            "block_size": runner.cache_config.block_size,
        }

    def hybrid_verify_deferred_steps(self):
        # The serial advances only after a real DecodePipeline.submit().
        return self.model_runner._decode_pipeline._pending_serial

    def start_hybrid_verify_trace(self):
        if self.model_runner.use_async_scheduling:
            raise ValueError("Step tracing requires synchronous scheduling")
        if getattr(self, "_hybrid_trace", None) is not None:
            raise ValueError("A hybrid verify trace is already active")
        runner = self.model_runner
        steps, requests = [], {}
        forward_start = 0
        start_forward = runner._start_paged_forward
        sample = runner._sample_paged_batch
        draw = runner._draw_paged_samples
        verify = runner._spec_decode_controller.verify
        runtime = runner._paged_attention_runtime
        rollback = runtime.commit_verify_state

        def forward(*args, **kwargs):
            nonlocal forward_start
            forward_start = perf_counter_ns()
            result, ms = _measure(start_forward, *args, **kwargs)
            state = runner._execute_model_state
            widths = [len(s.draft_token_ids) for s in state.decode_segments]
            steps.append(
                {
                    "decode_requests": len(widths),
                    "prefill_requests": len(state.prefill_reqs),
                    "prefill_tokens": sum(len(p.token_ids) for p in state.prefill_reqs),
                    "draft_widths": widths,
                    "graph_accept": state.greedy_verification is not None,
                    "accepted": [],
                    "target_forward_ms": ms,
                    "draw_samples_ms": 0.0,
                    "verify_tokens_ms": 0.0,
                    "rollback_ms": 0.0,
                    "rescanned": False,
                    "propose_ms": 0.0,
                }
            )
            return result

        def sample_and_record(*args, **kwargs):
            state = runner._execute_model_state
            for req in state.scheduler_output.scheduled_new_reqs:
                requests[req.req_id] = {
                    "input_ids": list(req.prompt_token_ids),
                    "tokens": [],
                    "top_logprobs": [],
                }
            lengths = {rid: len(req.token_ids) for rid, req in state.decode_reqs}
            result = sample(*args, **kwargs)
            steps[-1]["forward_to_sample_return_ms"] = (
                perf_counter_ns() - forward_start
            ) / 1e6
            # Score the target rows independently, outside every phase timer.
            for rid, row, token, _, _ in emitted_target_rows(runner, state, lengths):
                scores = score_token(np.asarray(row.astype(mx.float32)), token, top_k=5)
                requests[rid]["tokens"].append(token)
                requests[rid]["top_logprobs"].append(scores["top_logprobs"])
            return result

        def draw_samples(*args, **kwargs):
            # Includes verification. This duration overlaps verify_tokens_ms.
            result, ms = _measure(draw, *args, **kwargs)
            step = steps[-1]
            step["draw_samples_ms"] = ms
            # The device path has no separate controller.verify call.
            step["accepted"] = [
                len(row) - 1
                for row, width in zip(result[0], step["draft_widths"], strict=True)
                if width
            ]
            return result

        def verify_tokens(*args, **kwargs):
            result, ms = _measure(verify, *args, **kwargs)
            steps[-1]["verify_tokens_ms"] = ms
            return result

        def correct_state(*args, **kwargs):
            rescanned, ms = _measure(rollback, *args, **kwargs)
            steps[-1].update(rollback_ms=ms, rescanned=rescanned)
            return rescanned

        with ExitStack() as stack:
            for obj, name, hook in (
                (runner, "_start_paged_forward", forward),
                (runner, "_sample_paged_batch", sample_and_record),
                (runner, "_draw_paged_samples", draw_samples),
                (runner._spec_decode_controller, "verify", verify_tokens),
                (runtime, "commit_verify_state", correct_state),
            ):
                stack.enter_context(patch.object(obj, name, hook))
            if isinstance(runner._drafter, QwenMTPProposer):
                propose = runner._drafter.propose

                def draft(ctx):
                    result, ms = _measure(propose, ctx)
                    steps[-1]["propose_ms"] = ms
                    return result

                stack.enter_context(patch.object(runner._drafter, "propose", draft))
            self._hybrid_trace = stack.pop_all(), steps, requests

    def finish_hybrid_verify_trace(self):
        stack, steps, requests = self._hybrid_trace
        stack.close()
        self._hybrid_trace = None
        return {"steps": steps, "requests": list(requests.values())}
