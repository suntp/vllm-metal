# SPDX-License-Identifier: Apache-2.0
import mlx.core as mx
import pytest

from vllm_metal import envs
from vllm_metal.attention.impls import qsa_decode_pairs
from vllm_metal.attention.impls.qsa_decode_pairs import run_paged_head_pairs


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("count", [2, 3, 4, 5, 9])
def test_decode_head_pairs_preserve_two_pass_rounding_with_ragged_sparse_pages(count):
    per_request = 256
    block_rows = 16
    # Reverse the physical page mapping and select only every second 4-token
    # block. Keep distinct pages per request and a padded backing stride.
    table = mx.arange(count * per_request, dtype=mx.int32).reshape((count, per_request))
    table = mx.contiguous(table[:, ::-1])
    bank = mx.random.normal((count * per_request, 17, 2, 512), key=mx.random.key(14))
    bank = bank.astype(mx.bfloat16)[:, :block_rows]
    q = mx.random.normal((count, 16, 1, 256), key=mx.random.key(15)).astype(mx.bfloat16)
    picks = (8 * mx.arange(512)[:, None] + mx.arange(4)[None]).flatten()
    rows = [
        mx.concatenate([picks, mx.arange(4092, 4092 + i % 4, dtype=mx.int32)])
        for i in range(count)
    ]
    lengths = [2048 + i % 4 for i in range(count)]
    references = []
    for i, tokens in enumerate(rows):
        physical = table[i, tokens // block_rows]
        packed = bank[physical, tokens % block_rows]
        k, v = mx.split(packed.transpose(1, 0, 2)[None], 2, axis=-1)
        references.append(
            mx.fast.scaled_dot_product_attention(q[i : i + 1], k, v, scale=0.0625)
        )
    reference = mx.concatenate(references, axis=0)
    positions = mx.stack([mx.pad(row, [(0, max(lengths) - row.size)]) for row in rows])
    with mx.config.scoped_update(MLX_SDPA_BLOCKS=64):
        assert run_paged_head_pairs(q, bank, positions, lengths, table, 0.0625) is None
    candidate = run_paged_head_pairs(q, bank, positions, lengths, table, 0.0625)
    if candidate is None:
        pytest.skip("The installed Metal pipeline or stock SDPA is incompatible")
    assert mx.array_equal(reference.view(mx.uint16), candidate.view(mx.uint16)).item()


def test_decode_head_pairs_declines_malformed_bank():
    unsupported = mx.zeros((1, 16, 1, 256), dtype=mx.bfloat16)
    dummy = mx.zeros((1,), dtype=mx.int32)
    assert (
        run_paged_head_pairs(unsupported, dummy, dummy, [2048], dummy, 0.0625) is None
    )


def test_pair_probe_caches_compiled_pipeline_rejection(monkeypatch):
    calls = 0

    def unsupported(*args):
        nonlocal calls
        calls += 1
        raise ValueError("threadgroup exceeds the compiled pipeline limit")

    probe = qsa_decode_pairs._paired_pipeline_ready
    probe.cache_clear()
    try:
        monkeypatch.setattr(qsa_decode_pairs, "_launch", unsupported)
        assert probe() is False
        assert probe() is False
        assert calls == 1
    finally:
        probe.cache_clear()


def test_paired_attention_defaults_on_with_explicit_rollback(monkeypatch):
    key = "VLLM_METAL_QSA_PAIRED_ATTN"
    monkeypatch.delenv(key, raising=False)
    assert envs.environment_variables[key]() is True
    monkeypatch.setenv(key, "0")
    assert envs.environment_variables[key]() is False
