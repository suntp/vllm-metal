# SPDX-License-Identifier: Apache-2.0
"""Draft rollback retains only completed blocks inside the accepted prefix."""

from unittest.mock import Mock

import mlx.core as mx
import pytest
from mlx_vlm.models.qwen4_exp.language import QSAKVCache

from vllm_metal.v1.qwen4_mtp_proposer import Qwen4MTPProposer


@pytest.mark.parametrize(
    ("before", "trim", "after", "retained"),
    [
        (13, 1, 12, 3),
        (12, 1, 11, 2),
        (9, 2, 7, 1),
        (4, 1, 3, 0),
    ],
)
def test_qsa_draft_trim_keeps_only_whole_groups(before, trim, after, retained):
    cache = QSAKVCache()
    kv = mx.zeros((1, 2, before, 8))
    keys = mx.arange(before * 32).reshape(1, before, 32)
    blocks = mx.arange(before // 4 * 32).reshape(1, 1, before // 4, 32)
    cache.state = (kv, kv, keys, mx.arange(before)[None], blocks, 4)

    proposer = Qwen4MTPProposer(drafter=Mock(), controller=Mock())
    proposer.cache_budget.used_bytes = cache.nbytes
    proposer._trim_draft_cache(cache, trim)
    assert proposer.cache_budget.used_bytes == cache.nbytes

    assert cache.offset == after
    assert cache.index_keys.shape[1] == after
    assert cache.index_position_ids.shape[-1] == after
    if retained:
        assert cache.index_block_ratio == 4
        assert mx.array_equal(cache.index_block_keys, blocks[:, :, :retained]).item()
    else:
        assert cache.index_block_keys is None
        assert cache.index_block_ratio is None


def test_qwen4_k2_recurrence_takes_hc_not_lm_head_input():
    from types import SimpleNamespace

    hidden = mx.zeros((1, 2048))
    hc = mx.zeros((1, 8192))
    assert (
        Qwen4MTPProposer._draft_feedback(SimpleNamespace(draft_feedback_hc=hc), hidden)
        is hc
    )
