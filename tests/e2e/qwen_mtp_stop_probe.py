# SPDX-License-Identifier: Apache-2.0
"""Observe real target draws and state slots before the scheduler trims a window."""

from collections import defaultdict

import mlx.core as mx
import numpy as np

from tools.benchmark.hybrid_verify_probe import HybridVerifyProbe
from tools.speculative_parity import emitted_target_rows


class QwenMTPStopProbe(HybridVerifyProbe):
    def start_stop_probe(self):
        runner = self.model_runner
        assert runner.cache_config.mamba_cache_mode == "none"
        assert not hasattr(self, "_stop_frames")
        self._stop_frames = defaultdict(list)
        original = runner._sample_paged_batch

        def sample(*args, **kwargs):
            state = runner._execute_model_state
            lengths = {rid: len(req.token_ids) for rid, req in state.decode_reqs}
            drafts = {
                segment.req_id: list(segment.draft_token_ids)
                for segment in state.decode_segments
            }
            batch, scheduler_output = original(*args, **kwargs)
            rows = defaultdict(list)
            for rid, logits, token, _, _ in emitted_target_rows(runner, state, lengths):
                rows[rid].append((token, logits))
            for rid, token_rows in rows.items():
                index = batch.req_id_to_index[rid]
                tokens = [token for token, _ in token_rows]
                assert tokens == batch.sampled_tokens[index]
                scores = batch.sample_logprobs[index]
                width = runner._request_states[rid].sampling_params.logprobs
                assert width in (0, 5) and scores is not None
                probabilities = []
                for i, (token, logits) in enumerate(token_rows):
                    ids = scores.logprob_token_ids[i, : width + 1]
                    values = scores.logprobs[i, : width + 1]
                    assert len(ids) == width + 1 and ids[0] == token
                    raw = np.asarray(logits.astype(mx.float32)).astype(np.float64)
                    raw -= raw.max()
                    expected = raw - np.log(np.exp(raw).sum())
                    np.testing.assert_allclose(values, expected[ids], rtol=0, atol=2e-5)
                    if width:
                        assert len(set(ids[1:])) == width
                        np.testing.assert_array_equal(
                            np.sort(expected[ids[1:]]),
                            np.sort(np.partition(expected, -width)[-width:]),
                        )
                    probabilities.append(
                        {f"token_id:{i}": float(expected[i]) for i in ids}
                    )
                # In none mode, the first block of each group backs the live
                # recurrent state. Lookahead blocks do not prove slot reuse.
                state_slots = [
                    group[0] for group in runner._state_block_ids_by_req[rid]
                ]
                assert state_slots and all(slot > 0 for slot in state_slots)
                self._stop_frames[rid].append(
                    {
                        "tokens": tokens,
                        "scores": probabilities,
                        "draft_ids": drafts.get(rid, []),
                        "state_slots": state_slots,
                        "draft_bytes": runner._drafter.cache_budget.used_bytes,
                        "eos": runner._request_states[rid].sampling_params.eos_token_id,
                    }
                )
            return batch, scheduler_output

        runner._sample_paged_batch = sample
        return True

    def stop_probe_snapshot(self):
        runner = self.model_runner
        drafter = runner._drafter
        return {
            "frames": dict(self._stop_frames),
            "request_states": list(runner._request_states),
            "state_blocks": runner._state_block_ids_by_req,
            "draft_states": list(drafter._states),
            "draft_bytes": drafter.cache_budget.used_bytes,
        }
