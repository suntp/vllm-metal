# SPDX-License-Identifier: Apache-2.0
"""Resident PLE lookup parity and fallback contracts on small synthetic tables."""

import importlib
from unittest.mock import Mock

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
nn = pytest.importorskip("mlx.nn")
tree_flatten = pytest.importorskip("mlx.utils").tree_flatten
ShardedEmbedding = pytest.importorskip(
    "mlx_vlm.models.qwen4_exp.language"
).ShardedEmbedding
ple_resident = importlib.import_module("vllm_metal.v1.ple_resident")

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="MLX Metal is not available"
)


@pytest.fixture
def resident_table():
    def create(*, dtype=mx.bfloat16, quantized=True, shards=7, ranges=None):
        table = ShardedEmbedding(79, 128, shards)
        for shard in table.shards:
            shard.weight = (
                mx.arange(shard.weight.size).reshape(shard.weight.shape)
                if dtype == mx.uint8
                else shard.weight
            ).astype(dtype)
            if not quantized and dtype != mx.uint8:
                shard.weight = mx.concatenate(
                    [mx.full((1, table.dims), -0.0, dtype=dtype), shard.weight[1:]],
                    axis=0,
                )
        if quantized:
            table.shards = [
                nn.QuantizedEmbedding.from_embedding(shard, group_size=32, bits=4)
                for shard in table.shards
            ]
        ranges = ranges or ((0, 17), (17, 39), (39, 79))
        parent = nn.Module()
        parent.ngram_embedding = table
        parent.ngram_heads_offsets = mx.array(
            [low for low, _ in ranges], dtype=mx.int64
        )
        parent.ngram_heads_vocab_sizes = mx.array(
            [high - low for low, high in ranges], dtype=mx.int64
        )
        return parent, table, ranges

    return create


def assert_bit_equal(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected).item()
    bits = {mx.bfloat16: mx.uint16, mx.float16: mx.uint16, mx.float32: mx.uint32}
    dtype = bits.get(actual.dtype, actual.dtype)
    assert mx.array_equal(actual.view(dtype), expected.view(dtype)).item()


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 23, 3), (5, 1, 3)])
def test_lookup_is_bit_exact_without_host_sync(
    resident_table, monkeypatch, quantized, dtype, shape
):
    parent, table, ranges = resident_table(dtype=dtype, quantized=quantized)
    rng = np.random.default_rng(3)
    random_ids = np.column_stack(
        [rng.integers(low, high, size=shape[0] * shape[1]) for low, high in ranges]
    )
    boundary_ids = random_ids.copy()
    for column, (low, high) in enumerate(ranges):
        edges = [low, high - 1] + [
            row
            for offset in table.shard_offsets[1:-1]
            for row in (offset - 1, offset)
            if low <= row < high
        ]
        count = min(len(edges), len(boundary_ids))
        boundary_ids[:count, column] = edges[:count]
    indices = [
        mx.array(ids.reshape(shape), dtype=mx.int64)
        for ids in (random_ids, boundary_ids)
    ]
    expected = [table(ids) for ids in indices]
    mx.eval(expected)
    assert ple_resident.install_windowed_ple_lookup(parent) == 1

    dequantize = Mock(wraps=mx.dequantize)
    no_sync = Mock(side_effect=AssertionError("lookup synchronized with the host"))
    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", no_sync)
        patch.setattr(np, "array", no_sync)
        patch.setattr(np, "asarray", no_sync)
        patch.setattr(ple_resident, "_bound_rows", no_sync)
        patch.setattr(mx, "dequantize", dequantize)
        actual = [table(ids + mx.zeros_like(ids)) for ids in indices]
    assert dequantize.call_count == (len(indices) if quantized else 0)
    for result, baseline in zip(actual, expected, strict=True):
        assert_bit_equal(result, baseline)


@pytest.mark.parametrize("quantized", [True, False])
def test_largest_supported_window_selects_all_shards(resident_table, quantized):
    parent, table, _ = resident_table(
        quantized=quantized, shards=ple_resident._SHARD_WINDOW_MAX, ranges=((0, 79),)
    )
    ids = mx.array(
        [
            row
            for start, stop in zip(
                table.shard_offsets[:-1], table.shard_offsets[1:], strict=True
            )
            for row in (start, stop - 1)
        ],
        dtype=mx.int64,
    ).reshape(1, -1, 1)
    expected = table(ids)
    assert ple_resident.install_windowed_ple_lookup(parent) == 1
    if quantized:
        assert_bit_equal(table._host_gather(np.asarray(ids)), expected)
    assert_bit_equal(table(ids), expected)


@pytest.mark.parametrize("case", ["empty", "mismatched_heads", "scalar", "cpu"])
def test_ineligible_calls_use_stock_lookup(resident_table, monkeypatch, case):
    parent, table, _ = resident_table(dtype=mx.float32, quantized=False)
    ids = {
        "empty": mx.zeros((1, 0, 3), dtype=mx.int64),
        "mismatched_heads": mx.array([[[0, 12, 24, 78]]]),
        "scalar": mx.array(12),
        "cpu": mx.array([[[12, 24, 78]]]),
    }[case]
    original = ShardedEmbedding.__call__
    expected = table(ids)
    assert ple_resident.install_windowed_ple_lookup(parent) == 1
    calls = Mock()

    def stock_lookup(self, indices):
        calls()
        return original(self, indices)

    monkeypatch.setattr(ShardedEmbedding, "__call__", stock_lookup)
    device = mx.default_device()
    try:
        if case == "cpu":
            mx.set_default_device(mx.cpu)
        assert_bit_equal(table(ids), expected)
    finally:
        mx.set_default_device(device)
    calls.assert_called_once_with()


@pytest.mark.parametrize(
    "case",
    [
        "mixed_groups",
        "mixed_dtype",
        "mixed_shard_types",
        "uint8",
        "non_affine",
        "single_shard",
        "wide_window",
    ],
)
def test_unsupported_tables_keep_stock_results(resident_table, case):
    shards = {"single_shard": 1, "wide_window": ple_resident._SHARD_WINDOW_MAX + 1}.get(
        case, 7
    )
    parent, table, _ = resident_table(
        dtype=mx.uint8 if case == "uint8" else mx.float32,
        quantized=case != "uint8",
        shards=shards,
        ranges=((0, 79),) if case == "wide_window" else None,
    )
    if case in {"mixed_groups", "mixed_dtype", "mixed_shard_types", "non_affine"}:
        dense = nn.Embedding(table.shard_sizes[0], table.dims)
        if case == "mixed_dtype":
            dense.weight = dense.weight.astype(mx.float16)
        table.shards[0] = (
            dense
            if case == "mixed_shard_types"
            else nn.QuantizedEmbedding.from_embedding(
                dense,
                group_size=64 if case == "mixed_groups" else 32,
                bits=4,
                mode="mxfp4" if case == "non_affine" else "affine",
            )
        )
    ids = mx.array([[[0, 12, 24], [39, 68, 78]]], dtype=mx.int64)
    expected = table(ids)
    assert ple_resident.install_windowed_ple_lookup(parent) == 0
    assert type(table) is ShardedEmbedding
    assert_bit_equal(table(ids), expected)
    for row in (-1, 79):
        with pytest.raises(IndexError, match="outside the sharded vocabulary"):
            table(mx.array([row]))


@pytest.mark.parametrize(
    "case", ["negative", "past_end", "empty_range", "no_biases", "dense_mixed_dtype"]
)
def test_invalid_bounds_and_layouts_are_not_installed(resident_table, case):
    ranges = {
        "negative": ((-1, 17),),
        "past_end": ((0, 80),),
        "empty_range": ((17, 17),),
    }.get(case)
    parent, table, _ = resident_table(
        ranges=ranges, quantized=case != "dense_mixed_dtype"
    )
    if case == "no_biases":
        table.shards[0].biases = None
    elif case == "dense_mixed_dtype":
        table.shards[0].weight = table.shards[0].weight.astype(mx.float16)
    assert ple_resident.install_windowed_ple_lookup(parent) == 0
    assert type(table) is ShardedEmbedding


def test_install_preserves_parameters_and_only_adopts_stock_tables(
    resident_table, tmp_path
):
    from mlx_vlm.models.qwen4_exp.ple_storage import (
        QuantizedMMapNGramEmbedding,
        build_quantized_ple_manifest,
    )

    from tests.test_ple_reader import build_ple_checkpoint
    from vllm_metal.v1.ple_reader import ParallelPleReader

    class CustomShardedEmbedding(ShardedEmbedding):
        pass

    first, first_table, _ = resident_table()
    second, second_table, _ = resident_table(quantized=False)
    custom, custom_table, _ = resident_table()
    object.__setattr__(custom_table, "__class__", CustomShardedEmbedding)
    build_ple_checkpoint(tmp_path)
    manifest = tmp_path / "ple.json"
    build_quantized_ple_manifest(tmp_path, manifest)
    mmap = QuantizedMMapNGramEmbedding(manifest)
    parallel = ParallelPleReader.adopt(mmap, io_threads=1)
    others = [custom_table, mmap, parallel, nn.Embedding(79, 128)]
    model = nn.Module()
    model.layers = [first, second, custom]
    for table in others[1:]:
        parent = nn.Module()
        parent.ngram_embedding = table
        model.layers.append(parent)
    before = [(name, id(array)) for name, array in tree_flatten(model.parameters())]
    try:
        assert ple_resident.install_windowed_ple_lookup(model) == 2
        assert ple_resident.install_windowed_ple_lookup(model) == 0
        assert ple_resident.install_windowed_ple_lookup(object()) == 0
        assert first.ngram_embedding is first_table
        assert second.ngram_embedding is second_table
        assert (
            type(first_table)
            is type(second_table)
            is ple_resident.WindowedShardedEmbedding
        )
        assert [id(layer.ngram_embedding) for layer in model.layers[2:]] == [
            id(table) for table in others
        ]
        assert [
            (name, id(array)) for name, array in tree_flatten(model.parameters())
        ] == before
    finally:
        parallel.close()
