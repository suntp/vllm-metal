# SPDX-License-Identifier: Apache-2.0
"""Cross-request Qwen4 paths must preserve the isolated row reductions and state."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from vllm_metal.attention.caches.qsa_batch import prefix_pages
from vllm_metal.attention.impls import ple_batch

try:
    import mlx.core as mx
except ImportError as exc:
    if "No Metal device" not in str(exc):
        raise
    mx = None

requires_metal = pytest.mark.skipif(
    mx is None or not mx.metal.is_available(), reason="requires Metal"
)
_DECODE_CASES = [([1] * batch, batch) for batch in (1, 2, 4, 8)]


@requires_metal
def test_gdn_int8_gate_keeps_independent_activation_groups():
    from vllm_metal.attention.impls import qwen4_gdn_prefill as gdn
    from vllm_metal.attention.impls.qwen4_int8 import quantize_rows

    # One 128-channel head contains two independently scaled groups.
    values = mx.arange(128).astype(mx.bfloat16)
    y = mx.broadcast_to(values, (1, 1, 32, 128))
    packed = mx.zeros((1, 1, 12352), mx.bfloat16)
    packed[0, 0, 8192] = float("nan")
    weight = mx.ones((128,), mx.bfloat16)
    expected = quantize_rows(gdn._normalize(y, packed, weight, 1e-6))
    actual = gdn._encode_gated(y, packed, weight, 1e-6)
    for a, b in zip(actual, expected, strict=True):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@requires_metal
def test_tree_convolution_uses_current_history_extent():
    from vllm_metal.v1.mtp_tree.scan import branch_conv

    # History comes before all current nodes. Isolate the last tap.
    past = mx.zeros((2, 3, 8192), mx.bfloat16)
    weight = mx.zeros((8192, 4, 1), mx.bfloat16)
    weight[:, -1, :] = 1
    mixed = mx.broadcast_to(mx.array([1, 2], mx.bfloat16)[:, None], (1, 2, 8192))
    paths = mx.array([[0, 1, 2, 6], [3, 4, 5, 7]], mx.int32)
    batch = branch_conv(mixed, past, weight, paths)
    alone = branch_conv(
        mixed[:, 1:], past[1:], weight, mx.array([[0, 1, 2, 3]], mx.int32)
    )
    for a, b in zip(batch, alone, strict=True):
        assert mx.array_equal(a[:, 1:], b).item()


@requires_metal
def test_int8_prefill_preserves_packed_q8_columns_and_tail():
    from vllm_metal.attention.impls.qwen4_int8 import try_int8_prefill

    if not mx.metal.is_nax_available():
        pytest.skip("requires NAX")

    # One 127 per row gives an exact unit activation scale. Check each
    # dequantized column, including all groups and a partial final tile.
    ctx = SimpleNamespace(
        num_decode_requests=0, all_rows_consumed=False, qwen4_int8_input=None
    )
    cols = mx.arange(1025) % 512
    x = mx.eye(512, dtype=mx.bfloat16)[cols][None] * 127
    values = mx.arange(512 * 512).reshape(512, 512)
    codes = ((values * 37 + values // 512) % 256).astype(mx.uint8)
    scales = (1 + mx.arange(8) % 2).astype(mx.bfloat16)
    scales = mx.broadcast_to(scales, (512, 8))
    offsets = -mx.broadcast_to(mx.arange(512)[:, None] % 31, (512, 8)).astype(
        mx.bfloat16
    )
    y = try_int8_prefill(
        ctx, x, codes.view(mx.uint32), scales, offsets, bits=8, group_size=64
    )
    expected = codes.astype(mx.float32) * mx.repeat(scales, 64, axis=1) + offsets[:, :1]
    assert y is not None
    assert mx.array_equal(y[0], (expected.T[cols] * 127).astype(mx.bfloat16)).item()


@requires_metal
def test_int8_routed_prefill_preserves_experts_and_partial_tiles():
    from vllm_metal.attention.impls.qwen4_int8 import project_experts, quantize_rows

    if not mx.metal.is_nax_available():
        pytest.skip("requires NAX")

    def bank(a, b):
        # Each expert projects the mean of the input times its own factor.
        return SimpleNamespace(
            bits=4,
            group_size=64,
            weight=mx.full((2, 64, 8), 0x11111111, mx.uint32),
            scales=mx.ones((2, 64, 1), mx.bfloat16),
            biases=mx.broadcast_to(
                mx.array([a / 64 - 1, b / 64 - 1], mx.bfloat16)[:, None, None],
                (2, 64, 1),
            ),
        )

    rows = mx.array([1, 0, 1], mx.uint32)
    tiles = (
        mx.array([0, 1, 2, 0, 2, 0, 1, 0], mx.uint32),
        mx.array([2], mx.uint32),
    )
    x = mx.broadcast_to(mx.array([[1], [2]], mx.bfloat16), (2, 64))
    # Both gates saturate in BF16. Expert 1 has a negative up projection.
    # Double the odd channels and clear the even ones. Only the high
    # nibble should contribute, so a swapped K permutation is observable.
    up = bank(2, -2)
    odd = (mx.arange(64) % 2 == 1)[None, :, None]
    up.biases = mx.where(odd, up.biases, -mx.ones_like(up.biases))
    down = bank(2, 4)
    # Distinguish all adjacent output columns when lanes exchange BF16 pairs.
    columns = mx.arange(1, 65, dtype=mx.float32)
    down.biases = ((down.biases + 1) * columns[None, :, None] - 1).astype(mx.bfloat16)
    down.weight = mx.full(down.weight.shape, 0x12121212, mx.uint32)
    mid = project_experts(quantize_rows(x), bank(16, 32), rows, tiles, up=up)
    (out,) = project_experts(mid, down, rows, tiles, tiled=True)
    expected = mx.array([-512, -128, 128], mx.bfloat16)
    assert mx.all(out == expected[:, None, None] * columns).item()


@requires_metal
def test_int8_prefill_affine_signed_correction(monkeypatch):
    import mlx.nn as nn

    from vllm_metal.attention.context import PagedAttentionContext
    from vllm_metal.attention.impls import qwen4_prefill

    if not mx.metal.is_nax_available():
        pytest.skip("requires NAX")
    monkeypatch.setenv("VLLM_METAL_INT8_PREFILL", "1")
    monkeypatch.setenv("VLLM_METAL_DISABLE_NAX", "0")
    ctx = PagedAttentionContext(slot_mapping=list(range(65)), cu_seqlens=[0, 65])
    layer = nn.QuantizedLinear(512, 512, bias=False, group_size=128, bits=8)
    # Unsigned 200 represents a weight of 200 * 0.5 - 99 = 1.
    layer.weight = mx.full((512, 128), 0xC8C8C8C8, mx.uint32)
    layer.scales = mx.full((512, 4), 0.5, mx.bfloat16)
    layer.biases = mx.full((512, 4), -99, mx.bfloat16)
    layer.eval()
    # The two activation groups share one weight scale. Round-to-even
    # discards 0.5 in the first group and preserves it in the second.
    data = np.zeros((1, 65, 512), np.float32)
    data[..., 0], data[..., 1:5] = 127, 0.5
    data[..., 64], data[..., 65:68] = 63.5, 0.5
    data[:, -1] *= -1
    x = mx.array(data, mx.bfloat16)
    with patch.object(qwen4_prefill, "get_context", return_value=ctx):
        y = qwen4_prefill._project_matrix(layer, x)
        cached = ctx.qwen4_int8_input
        assert cached is not None
        qwen4_prefill._project_matrix(layer, x)
        assert ctx.qwen4_int8_input is cached
    assert mx.all(y[:, :-1] == 192).item()
    assert mx.all(y[:, -1] == -192).item()


@requires_metal
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_packed_projection_keeps_singleton_reduction(bits):
    import mlx.nn as nn

    from vllm_metal.attention.impls.qsa_varlen import project_singletons

    mx.random.seed(17)
    layer = nn.Linear(512, 128, bias=False)
    layer.set_dtype(mx.bfloat16)
    if bits is not None:
        layer = layer.to_quantized(group_size=64, bits=bits)
    x = mx.random.normal((1, 64, 512), dtype=mx.bfloat16)
    expected = mx.concatenate(
        [layer(x[:, i : i + 1]) for i in range(x.shape[1])], axis=1
    )
    actual = project_singletons(layer, x)
    assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("lengths", [(1,), (1, 1), (1,) * 4, (1,) * 8, (1, 2, 3, 5)])
@pytest.mark.parametrize("xp", [np, pytest.param(mx, marks=requires_metal)])
def test_prefix_pack_hash_and_accepted_tails(monkeypatch, lengths, xp):
    cu = np.cumsum([0, *lengths]).tolist()
    width = 3
    history = [list(range(i % 4)) for i in range(len(lengths))]
    params = tuple(
        xp.array(a, dtype=xp.int64) for a in ([7, 17, 9, 37], [19, 23, 31], [0, 19, 42])
    )
    tokens = xp.arange(cu[-1], dtype=xp.int64)[None]
    vals = xp.arange(2 * cu[-1], dtype=xp.float32).reshape(1, -1, 2)
    old = -xp.arange(len(lengths) * width * 2, dtype=xp.float32).reshape(-1, width, 2)

    def run(enabled):
        monkeypatch.setenv("VLLM_METAL_QWEN4_PLE_VARLEN", str(enabled))
        packed, positions = ple_batch.pack_with_prefixes(vals, old, cu, xp=xp)
        tails = ple_batch.packed_conv_tail_positions(
            cu, width, committed_rows=[min(n, 2) for n in lengths]
        )
        ids = ple_batch.packed_ngram_ids(
            tokens, history, cu, params, 2, 1, width, xp=xp
        )
        return packed, positions, packed[:, xp.array(tails)], ids

    for actual, expected in zip(run(1), run(0), strict=True):
        assert actual.dtype == expected.dtype
        assert xp.array_equal(actual, expected)


def test_prefix_pages_translate_only_writing_rows():
    batch = prefix_pages(
        [[7, 4], [], [7, 3, 6], [5]], [5, 0, 11, 4], (8, 4, 128), writing=[2, 0]
    )
    assert batch is not None
    assert batch.write_slots == (26, 16)
    np.testing.assert_array_equal(batch.pages[[0, 2, 3], 0], [7, 7, 5])
    np.testing.assert_array_equal(batch.pages[2], [7, 3, 6])


@pytest.mark.parametrize("second", [[], [2], [2, -1], [2, 8], [2, 3], [3, 5]])
def test_prefix_pages_reject_invalid_or_shared_writes(second):
    assert prefix_pages([[2, 3], second], [8, 5], (8, 4), writing=[0, 1]) is None


def _qsa_view(group, shape):
    import torch

    from vllm_metal.attention.caches.qsa import QSAPageView
    from vllm_metal.attention.caches.storage import CacheViews
    from vllm_metal.tensor_bridge import torch_to_mlx

    # Each run owns its in-place cache, including unused sentinel rows.
    backing = torch.randn(
        (shape[0], shape[1] + 1, *shape[2:]),
        generator=torch.Generator().manual_seed(group),
        dtype=torch.bfloat16,
    )
    view = QSAPageView.__new__(QSAPageView)
    view._views = CacheViews(
        SimpleNamespace(region_offsets=[0], buffers=[torch_to_mlx(backing)]),
        [backing[:, : shape[1]]],
    )
    view._rows_per_page = shape[1]
    view.group_index = group
    return view


def _graph_nodes(path, *roots):
    mx.export_to_dot(str(path), *roots)
    # Count vertices incident to graph edges independently of label formatting.
    nodes = set()
    for line in path.read_text().splitlines():
        if "->" in line:
            src, dst = line.split("->", 1)
            nodes.update((src.strip(), dst.strip().split()[0].rstrip(";")))
    assert nodes
    return len(nodes)


def _run_qsa(inner, x, offsets, widths, decode, *, enabled, graph=None):
    from vllm_metal.attention.caches.qsa import QSAPagedLayerCache
    from vllm_metal.attention.context import clear_context, prepare_grouped
    from vllm_metal.attention.impls import qsa, qsa_selection

    count = len(offsets)
    pages = 2 * count
    pool = QSAPagedLayerCache(
        _qsa_view(0, (pages, 16, 1, 256)),
        _qsa_view(1, (pages, 4, 128)),
        _qsa_view(2, (pages, 4, 128)),
    )
    wrapper = qsa.QSAPagedAttentionWrapper(inner, pool)
    tables = [
        [[pages - 1 - i, i], [pages - 1 - i], [i, pages - 1 - i]] for i in range(count)
    ]
    prepare_grouped(
        [(tables[i], offsets[i], widths[i]) for i in range(decode)],
        [(tables[i], widths[i], offsets[i]) for i in range(decode, count)],
        (16, 4, 16),
        merge_verify_windows=True,
        slotless_groups=frozenset({1}),
    )
    picks = []
    topk = qsa_selection.index_topk

    def record(*args, **kwargs):
        selected = topk(*args, **kwargs)
        picks.append(selected)
        return selected

    try:
        with (
            patch.object(qsa_selection, "index_topk", record),
            patch.object(
                qsa, "project_segments", wraps=qsa.project_segments
            ) as segments,
            patch.object(pool.kv, "write_batch", wraps=pool.kv.write_batch) as scatter,
            patch.object(pool.kv, "read_batch", wraps=pool.kv.read_batch) as gather,
        ):
            y = wrapper(x)
        packed_decode = enabled and count > 1 and decode == count == x.shape[1]
        assert scatter.call_count == gather.call_count == int(packed_decode)
        assert segments.call_count == (
            5 if enabled and count > 1 and not packed_decode else 0
        )
        state = [
            view.read_bank(0, pages)
            for view in (pool.kv, pool.raw_keys, pool.compressed_keys)
        ]
        state.extend(tail.raw_keys for tail in pool.verify_tails)
        nodes = _graph_nodes(graph, y, *state) if graph else None
        mx.eval(y, *state, *picks)
        if packed_decode:
            positions = gather.call_args.args[1].tolist()
            for past, row in zip(offsets, positions, strict=True):
                # A permutation of all dense blocks can pass output tolerance.
                if (past + 1) // 4 <= 2:
                    assert row[: past + 1] == list(range(past + 1))
        return y, state, picks, nodes
    finally:
        clear_context()


def _qsa_layer(*, quantized=False, paired=False):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpAttention

    from tests.attention.test_qwen4_paged_state import _tiny_qwen4_config
    from vllm_metal.attention.impls.qwen4_prefill import _PrefillLinear

    cfg = replace(_tiny_qwen4_config(), indexer_head_dim=128, indexer_n_heads=4)
    if quantized:
        cfg = replace(cfg, hidden_size=512, num_attention_heads=4)
    if paired:
        cfg = replace(
            cfg,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            indexer_budget=2048,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "mrope_section": [12, 10, 10],
            },
        )
    inner = Qwen4ExpAttention(cfg).eval()
    inner.set_dtype(mx.bfloat16)
    if quantized:
        # Match the installed prefill wrappers while keeping the layer small.
        inner.q_proj = inner.q_proj.to_quantized(group_size=64, bits=8)
        for name in ("k_proj", "v_proj", "o_proj", "index_qk_proj"):
            parent = inner.indexer if name == "index_qk_proj" else inner
            layer = getattr(parent, name).to_quantized(group_size=64, bits=8)
            setattr(parent, name, _PrefillLinear(layer))
        inner.eval()
    mx.eval(inner.parameters())
    return inner


def _compare_qsa(
    monkeypatch, offsets, widths, decode, *, tied=False, graph=None, quantized=False
):
    mx.random.seed(88)
    inner = _qsa_layer(quantized=quantized)
    x = mx.random.normal((1, sum(widths), 512 if quantized else 32), dtype=mx.bfloat16)
    if tied:
        inner.indexer.index_qk_proj.weight = mx.zeros_like(
            inner.indexer.index_qk_proj.weight
        )
    mx.eval(x)
    monkeypatch.setenv("VLLM_METAL_QSA_BATCH_INDEX", "1")
    monkeypatch.setenv("VLLM_METAL_QSA_PAGED_INDEX", "1")
    monkeypatch.setenv("VLLM_METAL_QSA_PAIRED_ATTN", "0")

    def run(enabled):
        monkeypatch.setenv("VLLM_METAL_QSA_VARLEN_DECODE", str(enabled))
        monkeypatch.setenv("VLLM_METAL_QSA_VARLEN_PROJECTIONS", str(enabled))
        return _run_qsa(inner, x, offsets, widths, decode, enabled=enabled, graph=graph)

    ref, old, picks, baseline = run(0)
    got, new, batched, nodes = run(1)
    for a, b in zip(old, new, strict=True):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
    if len(offsets) > 1 and decode == x.shape[1]:
        sparse = [i for i, p in enumerate(offsets) if (p + 1) // 4 > 2]
        assert len(batched) == int(bool(sparse))
        if sparse:
            assert mx.array_equal(
                batched[0][mx.array(sparse)], mx.concatenate(picks)
            ).item()
        # Masked SDPA may use a different reduction over the padded key axis.
        np.testing.assert_allclose(
            got.astype(mx.float32), ref.astype(mx.float32), rtol=0.008, atol=0.002
        )
    else:
        assert mx.array_equal(got, ref).item()
        for a, b in zip(picks, batched, strict=True):
            assert mx.array_equal(a, b).item()
    return nodes, baseline


@requires_metal
@pytest.mark.parametrize("last", [2054, 2055])
@pytest.mark.parametrize(
    ("count", "width"), [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2), (3, 3)]
)
def test_qsa_paired_decode_preserves_outputs_and_all_pages(
    monkeypatch, last, count, width
):
    from vllm_metal.attention.caches.qsa import QSAPagedLayerCache
    from vllm_metal.attention.context import clear_context, get_context, prepare_grouped
    from vllm_metal.attention.impls import qsa

    mx.random.seed(32)
    inner = _qsa_layer(quantized=True, paired=True)
    x = mx.random.normal((1, count * width, 512), dtype=mx.bfloat16)
    offsets = [2051, 2052, 2053][: count - 1] + [last]
    for flag in ("PAIRED_ATTN", "BATCH_INDEX", "PAGED_INDEX"):
        monkeypatch.setenv(f"VLLM_METAL_QSA_{flag}", "1")

    def run(enabled, *, unavailable=False):
        monkeypatch.setenv("VLLM_METAL_QSA_VARLEN_DECODE", str(int(enabled)))
        pool = QSAPagedLayerCache(
            _qsa_view(0, (8, 1056, 2, 512)),
            _qsa_view(1, (4, 4, 128)),
            _qsa_view(2, (8, 264, 128)),
        )
        wrapper = qsa.QSAPagedAttentionWrapper(inner, pool)
        prepare_grouped(
            [
                ([[7 - i, i], [3 - i], [i, 7 - i]], past, width)
                for i, past in enumerate(offsets)
            ],
            [],
            (1056, 4, 1056),
            merge_verify_windows=True,
            slotless_groups=frozenset({1}),
        )
        try:
            if width > 1:
                get_context().qwen4_mtp_max_seqs = count + 1
            with (
                patch.object(
                    qsa, "score_paged_index_batch", wraps=qsa.score_paged_index_batch
                ) as scores,
                patch.object(
                    wrapper, "_finish_paired_rows", wraps=wrapper._finish_paired_rows
                ) as finish,
                patch.object(
                    pool.kv, "write_batch", wraps=pool.kv.write_batch
                ) as scatter,
                patch.object(
                    qsa, "run_paged_head_pairs", wraps=qsa.run_paged_head_pairs
                ) as pairs,
            ):
                if unavailable:
                    pairs.return_value = None
                out = wrapper(x)
            packed_verify = enabled and width > 1
            if packed_verify:
                assert pairs.call_count == 1
                picks, ends = pairs.call_args.args[2:4]
                assert picks.shape == (count * width, 512)
                assert ends == [p + d + 1 for p in offsets for d in range(width)]
            else:
                assert pairs.call_count == width
                for depth, pair in enumerate(pairs.call_args_list):
                    assert pair.args[2].shape == (count, 512)
                    assert pair.args[3] == [p + depth + 1 for p in offsets]
            assert scatter.call_count == int(width == 1 and enabled)
            result = [out]
            if width == 1:
                result.append(pairs.call_args.args[2])
            if width > 1:
                # The second depth may close a group that the first cannot read.
                packed = [
                    c
                    for c in scores.call_args_list
                    if c.args[0].shape[0] == count * width
                ]
                assert len(packed) == int(enabled)
                # Compare the selected blocks in the original depth-major order.
                if packed_verify:
                    result.extend(
                        picks[r * width + d] for d in range(width) for r in range(count)
                    )
                else:
                    for call in finish.call_args_list:
                        result.extend(row.blocks.reshape(-1) for row in call.args[0])
                accepted = [1, width, 1, 2][:count]
                if len(pool.verify_tails) == 1 and isinstance(
                    pool.verify_tails[0], qsa.QSAPairTails
                ):
                    assert width == 2 and enabled
                    tails = pool.verify_tails[0]
                    for i, offset in enumerate(offsets):
                        for depth in range(2):
                            size = (offset + depth + 1) % 4
                            result.append(tails.raw_keys[2 * i + depth, :size])
                else:
                    assert [tail.row for tail in pool.verify_tails] == list(
                        range(count)
                    )
                    for tail, keep in zip(pool.verify_tails, accepted, strict=True):
                        if width == 2:
                            result.extend(tail.accepted_rows(k) for k in (1, 2))
                        else:
                            result.append(tail.raw_keys)
                        if not enabled:
                            tail.commit(keep)
                if enabled:
                    from vllm_metal.attention.caches.qsa import commit_verify_tails

                    commit_verify_tails(pool.verify_tails, accepted)
            result.extend(
                [
                    v.read_bank(0, v.layout[0][0])
                    for v in (pool.kv, pool.raw_keys, pool.compressed_keys)
                ]
            )
            mx.eval(*result)
            return result
        finally:
            clear_context()

    expected = run(False)
    # Forced gather must preserve both request order and rollback state.
    for unavailable in (False, True) if width > 1 else (False,):
        actual = run(True, unavailable=unavailable)
        for a, b in zip(expected, actual, strict=True):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


@requires_metal
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
def test_qsa_decode_batches(monkeypatch, batch):
    _compare_qsa(monkeypatch, [16] * batch, [1] * batch, batch)


@requires_metal
def test_qsa_dense_batch_without_any_complete_group(monkeypatch):
    _compare_qsa(monkeypatch, [0, 2], [1, 1], 2)


@requires_metal
@pytest.mark.parametrize("tied", [False, True])
def test_qsa_decode_mixed_prefixes_and_partial_pages(monkeypatch, tied):
    offsets = [0, 7, 10, 11, 12, 15, 16, 22]
    _compare_qsa(monkeypatch, offsets, [1] * 8, 8, tied=tied)


@requires_metal
@pytest.mark.parametrize(
    "offsets,widths,decode",
    [
        ([15, 3, 0, 1], [1, 1, 3, 5], 2),
        ([10, 15, 3], [2, 3, 1], 3),
        ([11, 15, 0], [2, 3, 4], 2),
    ],
)
def test_qsa_segment_projections(monkeypatch, offsets, widths, decode):
    _compare_qsa(monkeypatch, offsets, widths, decode)


@requires_metal
@pytest.mark.parametrize("widths", [[1] * 8, [2, 3, 1]])
def test_qsa_affine8_wrapped_projections(monkeypatch, widths):
    offsets = [11, 16, 12, 0, 7, 15, 10, 18][: len(widths)]
    _compare_qsa(monkeypatch, offsets, widths, len(widths), quantized=True)


@requires_metal
def test_qsa_decode_graph_is_bounded(monkeypatch, tmp_path):
    def count(batch):
        return _compare_qsa(
            monkeypatch,
            [7, 16] * (batch // 2),
            [1] * batch,
            batch,
            graph=tmp_path / "qsa.dot",
        )

    small, _ = count(2)
    large, reference = count(8)
    assert large < reference
    assert large <= small + 8


def _gdn_layer():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet

    from tests.attention.test_qwen4_paged_state import _tiny_qwen4_config

    cfg = replace(
        _tiny_qwen4_config(),
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_value_heads=2,
        output_gate_type="sigmoid",
    )
    inner = Qwen4ExpGatedDeltaNet(cfg).eval()
    inner.set_dtype(mx.bfloat16)
    return inner


def _step_context(widths, decode):
    from vllm_metal.attention.context import PagedAttentionContext

    return PagedAttentionContext(
        slot_mapping=[],
        offsets=[7] * len(widths),
        state_slot_mapping=[6, 1, 4, 2, 0, 8, 5, 3][: len(widths)],
        cu_seqlens=np.cumsum([0, *widths]).tolist(),
        num_decode_requests=decode,
        num_decode_tokens=sum(widths[:decode]),
        ngram_context=[[1, i] for i in range(len(widths))],
    )


def _new_state(dim, width, *, recurrent=False):
    from tests.stub_runner import make_state_cache

    cache = make_state_cache(
        num_layers=1,
        max_seqs=9,
        conv_kernel_dim=width + 1,
        conv_dim=dim,
        num_v_heads=2 if recurrent else None,
        value_head_dim=128,
        key_head_dim=128,
        dtype=mx.bfloat16,
    )
    cache.conv_states[0] = mx.random.normal(
        (9, width, dim), dtype=mx.bfloat16, key=mx.random.key(29)
    )
    if recurrent:
        cache.recurrent_states[0] = mx.random.normal(
            (9, 2, 128, 128), key=mx.random.key(30)
        )
    return cache


@requires_metal
@pytest.mark.parametrize(
    "widths,decode,accepted",
    [
        ([1, 1, 2, 5], 2, None),
        ([2, 3, 1], 3, [1, 2, 1]),
        ([3, 2, 4], 2, [3, 2]),
    ],
)
def test_gdn_varlen_stash_and_commit(monkeypatch, widths, decode, accepted):
    from vllm_metal.attention.impls import linear
    from vllm_metal.attention.impls.gdn_spec import apply_spec_decode_acceptance

    monkeypatch.setenv("VLLM_METAL_GDN_LAZY_KERNELS", "1")
    inner = _gdn_layer()
    ctx = _step_context(widths, decode)
    x = mx.random.normal((1, sum(widths), inner.hidden_size), dtype=mx.bfloat16)
    monkeypatch.setattr(linear, "get_context", lambda: ctx)

    def run(enabled):
        monkeypatch.setenv("VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK", str(enabled))
        cache = _new_state(inner.conv_dim, 3, recurrent=True)
        cache.set_pending_conv_state(
            0,
            [4, 6, 1],
            (mx.arange(9 * inner.conv_dim).reshape(3, 3, -1) / 8192).astype(
                mx.bfloat16
            ),
        )
        layer = linear.GDNPagedAttentionWrapper(inner, 0, 0, cache)
        lazy = layer._gdn_lazy
        with patch.object(
            lazy, "qwen4_prefill_norm_gate", wraps=lazy.qwen4_prefill_norm_gate
        ) as gate:
            output = layer(x)
        assert gate.call_count == enabled
        pending = cache.pending_conv_state(0, ctx.state_slot_mapping)
        assert pending is not None
        arrays = [output, pending]
        if accepted:
            (stash,) = cache.spec_verify_stash.layers
            arrays.extend(
                [stash.mixed_qkv, stash.q, stash.k, stash.v, stash.g, stash.beta]
            )
            arrays.append(cache.pending_recurrent_states[0])
            mx.eval(*arrays)
            assert apply_spec_decode_acceptance(cache, lazy, accepted) == (
                accepted != widths[:decode]
            )
            assert cache.spec_verify_stash is None
        cache.apply_pending_states()
        arrays.extend([cache.conv_states[0], cache.recurrent_states[0]])
        mx.eval(*arrays)
        return arrays

    for ref, got in zip(run(0), run(1), strict=True):
        assert mx.array_equal(ref, got).item()


@requires_metal
@pytest.mark.parametrize("widths,decode", [*_DECODE_CASES, ([1, 2, 3, 5], 2)])
def test_gdn_conv_fallback_preserves_slots_and_deferred_tails(
    monkeypatch, widths, decode
):
    from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper

    monkeypatch.setenv("VLLM_METAL_GDN_LAZY_KERNELS", "1")
    inner = _gdn_layer()
    ctx = _step_context(widths, decode)
    x = mx.random.normal((1, sum(widths), inner.conv_dim), dtype=mx.bfloat16)

    def run(enabled):
        monkeypatch.setenv("VLLM_METAL_QWEN4_GDN_VARLEN_PREWORK", str(enabled))
        cache = _new_state(inner.conv_dim, 3)
        layer = GDNPagedAttentionWrapper(inner, 0, 0, cache)
        state = layer._prepare_gdn_forward_state(x[..., : inner.hidden_size], ctx)
        with (
            patch.object(layer._gdn_lazy, "try_conv_decode", return_value=None),
            patch.object(layer._gdn_lazy, "try_conv_prefill", return_value=None),
            patch.object(
                cache, "gather_conv_rows", wraps=cache.gather_conv_rows
            ) as gather,
            patch.object(
                cache, "write_conv_rows", wraps=cache.write_conv_rows
            ) as scatter,
        ):
            y = layer._run_conv(x, state)
            batched = enabled and len(widths) > 1
            assert gather.call_count == int(batched)
            writes = 1 if batched else len(widths)
            assert scatter.call_count == (0 if decode < len(widths) else writes)
        assert cache.has_pending_conv_state(0) == (decode < len(widths))
        cache.apply_pending_conv_state(0)
        mx.eval(y, cache.conv_states[0])
        return y, cache.conv_states[0]

    for ref, got in zip(run(0), run(1), strict=True):
        assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


@requires_metal
@pytest.mark.parametrize("widths,decode", [*_DECODE_CASES, ([2, 3, 1, 4], 3)])
def test_ple_layer_preserves_conv_state_after_acceptance(monkeypatch, widths, decode):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer

    from tests.attention.test_qwen4_paged_state import _tiny_qwen4_config
    from vllm_metal.attention.impls import ple

    inner = Qwen4ExpPLELayer(_tiny_qwen4_config(), 0, 0).eval()
    inner.set_dtype(mx.bfloat16)
    ctx = _step_context(widths, decode)
    monkeypatch.setattr(ple, "get_context", lambda: ctx)
    dim = inner.hc_count * inner.hidden_size
    x = mx.random.normal((1, sum(widths), dim), dtype=mx.bfloat16)
    ids = mx.arange(sum(widths), dtype=mx.int32)[None]

    def run(enabled):
        monkeypatch.setenv("VLLM_METAL_QWEN4_PLE_VARLEN", str(enabled))
        cache = _new_state(dim, inner.short_conv_state_len)
        layer = ple.PLEPagedWrapper(inner, 0, 0, cache)
        with patch.object(
            ple_batch, "gather_with_prefixes", wraps=ple_batch.gather_with_prefixes
        ) as gather:
            y = layer(x, ids, None, None)
        assert gather.call_count == (2 if enabled and len(widths) > 1 else 0)
        if widths[0] > 1:
            ple.apply_ple_verify_acceptance(cache, [1, 2, 1])
        mx.eval(y, cache.conv_states[0])
        return y, cache.conv_states[0]

    for ref, got in zip(run(0), run(1), strict=True):
        assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


@requires_metal
def test_qsa_excludes_unsupported_modes_before_writes():
    from vllm_metal.attention.impls.qsa_varlen import supports_packed_qsa

    inner, ctx = _qsa_layer(), _step_context([1, 1], 2)
    x = mx.zeros((1, 2, 32), dtype=mx.bfloat16)
    assert supports_packed_qsa(inner, ctx, x)
    for unsupported in (
        replace(ctx, qwen4_final_tail_rows=1),
        replace(ctx, segment_positions=[None, None]),
        replace(ctx, cu_seqlens=[0, 2, 2]),
        replace(ctx, all_rows_consumed=True),
    ):
        assert not supports_packed_qsa(inner, unsupported, x)
    assert not supports_packed_qsa(inner, ctx, x.astype(mx.float16))
    inner.train()
    assert not supports_packed_qsa(inner, ctx, x)


@requires_metal
def test_prefix_gather_graph_is_bounded(monkeypatch, tmp_path):
    def nodes(n, enabled):
        monkeypatch.setenv("VLLM_METAL_QWEN4_PLE_VARLEN", str(enabled))
        x = mx.ones((1, n, 8), dtype=mx.bfloat16)
        history = mx.ones((n, 3, 8), dtype=x.dtype)
        mx.eval(x, history)
        packed, _ = ple_batch.pack_with_prefixes(x, history, list(range(n + 1)), xp=mx)
        return _graph_nodes(tmp_path / "prefix.dot", packed)

    assert nodes(2, 1) == nodes(8, 1) < nodes(8, 0)
