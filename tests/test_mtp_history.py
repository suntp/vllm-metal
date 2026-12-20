# SPDX-License-Identifier: Apache-2.0
"""Small CPU-only checks for the two paged MTP history shards."""

from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import QSAKVCache

from vllm_metal.v1.kv_offload.mtp_history import DraftHistory, HistoryLayout


def test_restored_draft_bridges_chunks_and_excludes_lookahead():
    with mx.stream(mx.cpu):
        layout = HistoryLayout(("left", "right"), 4, 2, 2, 2, 4)
        data = mx.arange(36).reshape(1, 2, 9, 2).astype(mx.bfloat16)
        raw = mx.arange(18).reshape(1, 9, 2).astype(mx.bfloat16)
        cache = QSAKVCache()
        cache.state = (data, -data, raw, mx.arange(9)[None])
        source = SimpleNamespace(cache=[cache], next_position=9, round_appended=2)
        history = DraftHistory.__new__(DraftHistory)
        history.layout = layout
        history.groups = (0, 1)
        first, last = [mx.full((4,), i, dtype=mx.bfloat16) for i in (1, 2)]
        left, right = history._pack(source, 0, 2, mx.stack([first, last]))
        # Scheduler owns independent block tables. Reverse one group's pages.
        shards = [mx.stack([left[1], left[0]]), right]
        assert [x.shape[1] for x in shards] == list(layout.extra.values())
        history.pages = SimpleNamespace(
            gather_rows=lambda i, ids, width=None: shards[i][ids, :width]
        )
        pr = SimpleNamespace(
            req_id="revisit", start_pos=8, block_ids=[[1, 0], [0, 1]], token_ids=[1]
        )
        dst = SimpleNamespace(
            cache=[QSAKVCache()], next_position=8, pending_hidden=None
        )
        budget = SimpleNamespace(used_bytes=0, peak_bytes=0, limit_bytes=1 << 20)
        worker = SimpleNamespace(
            _states={},
            cache_budget=budget,
            _reservation=lambda *_: 512,
            _state_at=lambda *a, **kw: dst,
        )
        history.restore(pr, worker)
        assert dst.next_position == dst.cache[0].offset == 7
        assert mx.array_equal(dst.pending_hidden, last[None])
        expected = (data[:, :, :7], -data[:, :, :7], raw[:, :7], mx.arange(7)[None])
        for result, ref in zip(dst.cache[0].state[:4], expected, strict=True):
            assert mx.array_equal(result, ref)
        assert budget.used_bytes == dst.cache[0].nbytes
        # A page from the wrong logical position can't complete the chain.
        dst.pending_hidden = None
        pr.block_ids[1].reverse()
        history.restore(pr, worker)
        assert dst.pending_hidden is None
        assert budget.used_bytes == dst.cache[0].nbytes
