# SPDX-License-Identifier: Apache-2.0
"""Score one Qwen4 decode row without gathering the index key bank."""

import math
from functools import cache

import mlx.core as mx

from vllm_metal.attention.impls.qwen4_verify import VerifyFusion
from vllm_metal.metal import _read_v2_metal_source


def _decode_tile(nax: bool) -> int:
    return 32 if nax else 8


@cache
def _decode_kernel(nax: bool, verify: bool = False, ragged: bool = False, close=False):
    header = f"#define QSA_NAX {int(nax)}\n#define QSA_TILE {_decode_tile(nax)}\n"
    header += f"#define QSA_VERIFY {int(verify)}\n"
    header += f"#define QSA_RAGGED {int(ragged)}\n"
    if close:
        header += "#define QSA_CLOSE 1\n"
    if nax:
        header += (
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace mpp::tensor_ops;\n"
        )
    return mx.fast.metal_kernel(
        name=("qwen4_qsa_branch_ragged" if ragged else "qwen4_qsa_branch")
        if close
        else "qwen4_qsa_tree_index_nax"
        if ragged
        else "qwen4_qsa_mtp_index_nax"
        if verify
        else ("qwen4_qsa_decode_index_nax" if nax else "qwen4_qsa_decode_index"),
        input_names=[
            "query",
            "keys",
            "pages",
            "lengths" if verify else "padding",
            "divisor",
        ]
        + (["chunks"] if ragged else [])
        + (["closed", "paths"] if close else []),
        output_names=["scores"],
        ensure_row_contiguous=False,
        header=header,
        source=_read_v2_metal_source("qwen4_qsa_decode_index.metal"),
        compile_options={"math_mode": "safe"},
    )


@cache
def _score_parameters(tile: int) -> tuple[tuple[mx.array, ...], mx.array]:
    # The grid gives the padded length. Only the final tile's padding varies.
    padding = tuple(mx.array(i, mx.uint32) for i in range(tile))
    return padding, mx.array(math.sqrt(128), mx.float32)


@cache
def _score_check(
    nax: bool,
    layout: tuple[int, int, int],
    tail: int,
    alignment: int,
    large: bool,
    constant_pages: bool,
) -> VerifyFusion:
    return VerifyFusion(
        f"QSA index scores and blocks (NAX={nax}, {layout=}, {tail=}, "
        f"{alignment=}, {large=}, {constant_pages=})"
    )


def decode_score_check(
    length: int, page_rows: int, page_stride: int, row_stride: int, nax: bool
) -> VerifyFusion:
    # MLX 0.32.5 flattens the heads to M=4. FP32, K=128 and N>512 select
    # regular Steel GEMM, never GEMV or split-K. Keep its 32/64 (SIMD)
    # and 64/128 (NAX) column alignment, plus NAX's 32-column subgroup.
    # Padding is a runtime input. Separate full tiles from partial ones,
    # and partial NAX tiles whose first 16 columns are all valid.
    remainder = length % _decode_tile(nax)
    tail = 0 if not remainder else 1 + remainder // 16
    alignment = math.gcd(length, 128 if nax else 64) if length % 32 == 0 else 0
    return _score_check(
        nax,
        (page_rows, page_stride, row_stride),
        tail,
        alignment,
        large=not nax and 4 * length >= 1 << 20,  # Large-device SIMD tiling.
        constant_pages=length <= 7 * page_rows,  # MLX passes <8 IDs as constant.
    )


def score_decode_index(
    query: mx.array, keys: mx.array, pages: mx.array, length: int, nax: bool
) -> mx.array:
    """Score one rotated query with the same FP32 GEMM as the gathered prefix."""
    tile = _decode_tile(nax)
    padding, divisor = _score_parameters(tile)
    return _decode_kernel(nax)(
        inputs=[query, keys, pages, padding[-length % tile], divisor],
        grid=(32, (length + tile - 1) // tile, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, length)],
        output_dtypes=[mx.float32],
    )[0]


_ONE_ROW = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        uint page = pages[row / PAGE_ROWS];
        constexpr uint q_offset = 0;
        const uint score_offset = row;
"""


_BATCH_ROWS = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        const uint request = thread_position_in_grid.z;
        const uint score_offset = request * lengths[0] + row;
        if (row >= lengths[request + 1]) {
            if (lane == 0) scores[score_offset] = -INFINITY;
            return;
        }
        const uint q_offset = request * 512;
        const uint page = pages[request * pages_shape[1] + row / PAGE_ROWS];
"""


_SCORE_BODY = r"""
        ulong at = ulong(page) * PAGE_STRIDE + ulong(row % PAGE_ROWS) * ROW_STRIDE;
        float a = 0, b = 0, c = 0, d = 0;
        for (uint i = lane; i < 128; i += 32) {
            float x = float(keys[at + i]);
            a = fma(x, float(query[q_offset + i]), a);
            b = fma(x, float(query[q_offset + 128 + i]), b);
            c = fma(x, float(query[q_offset + 256 + i]), c);
            d = fma(x, float(query[q_offset + 384 + i]), d);
        }
        a = max(simd_sum(a), 0.0f);
        b = max(simd_sum(b), 0.0f);
        c = max(simd_sum(c), 0.0f);
        d = max(simd_sum(d), 0.0f);
        if (lane == 0) scores[score_offset] = ((a + b) + (c + d)) / sqrt(128.0f);
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_score_paged_index",
        input_names=["query", "keys", "pages"],
        output_names=["scores"],
        ensure_row_contiguous=False,
        source=_ONE_ROW + _SCORE_BODY,
    )


def score_paged_index(
    query: mx.array,
    keys: mx.array,
    pages: mx.array,
    page_stride: int,
    row_stride: int,
    length: int,
) -> mx.array:
    """Return one FP32 score per complete block in logical token order."""
    return _kernel()(
        inputs=[mx.contiguous(query), keys, pages],
        template=[
            ("PAGE_ROWS", keys.shape[1]),
            ("PAGE_STRIDE", page_stride),
            ("ROW_STRIDE", row_stride),
        ],
        grid=(32, length, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, length)],
        output_dtypes=[mx.float32],
    )[0]


@cache
def _batch_kernel():
    return mx.fast.metal_kernel(
        name="qsa_decode_score_paged_index_batched",
        input_names=["query", "keys", "pages", "lengths"],
        output_names=["scores"],
        ensure_row_contiguous=False,
        source=_BATCH_ROWS + _SCORE_BODY,
    )


def score_paged_index_batch(query, keys, pages, page_stride, row_stride, lengths):
    """Return row-major per-request scores; padding is negative infinity."""
    width = max(lengths)
    return _batch_kernel()(
        inputs=[
            mx.contiguous(query),
            keys,
            mx.contiguous(pages),
            mx.array([width, *lengths], dtype=mx.uint32),
        ],
        template=[
            ("PAGE_ROWS", keys.shape[1]),
            ("PAGE_STRIDE", page_stride),
            ("ROW_STRIDE", row_stride),
        ],
        grid=(32, width, len(lengths)),
        threadgroup=(32, 4, 1),
        output_shapes=[(len(lengths), 1, width)],
        output_dtypes=[mx.float32],
    )[0]


def score_verify_index(query, keys, pages, lengths, width):
    """Pack verification heads and depths, sharing full tiles of common pages."""
    columns = max(lengths)
    layout = mx.array([columns, *lengths], dtype=mx.uint32)
    return score_verify_layout(query, keys, pages, layout, width, columns)


def verify_chunks(widths):
    """Assign up to four queries sharing one physical KV table to a tile."""
    tiles = []
    base = 0
    for width in widths:
        if width <= 0:
            raise ValueError("Empty verification lane")
        tiles.extend((base + i, min(4, width - i)) for i in range(0, width, 4))
        base += width
    return mx.array(tiles, mx.int32)


def score_verify_layout(
    query, keys, pages, layout, width, columns, chunks=None, closing=None
):
    """Use a device-resident score pitch and one visible length per row."""
    rows = layout.size - 1
    _, divisor = _score_parameters(32)
    if chunks is None:
        if rows % width:
            raise ValueError("Unequal windows require explicit QSA row groups")
        tiles = (rows // width) * ((width + 3) // 4)
    else:
        tiles = chunks.shape[0]
    extra = 0
    if closing is not None:
        closed, paths = closing
        if (
            closed.shape != (rows, 128)
            or closed.dtype != mx.bfloat16
            or query.shape != (rows, 4, 1, 128)
            or query.dtype != mx.bfloat16
            or paths.ndim != 2
            or paths.shape[0] != rows
            or paths.dtype != mx.int32
            or not paths.shape[1]
        ):
            raise ValueError("Incompatible QSA tree index layout")
        extra = min(width, 4) * paths.shape[1]
    return _decode_kernel(
        True, verify=True, ragged=chunks is not None, close=closing is not None
    )(
        inputs=[
            mx.contiguous(query),
            keys,
            mx.contiguous(pages),
            layout,
            divisor,
        ]
        + ([chunks] if chunks is not None else [])
        + ([] if closing is None else [mx.contiguous(v) for v in closing]),
        template=[("WINDOW", width)],
        grid=(32, (columns + 31) // 32 + extra, tiles),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, 1, columns)],
        output_dtypes=[mx.float32],
    )[0]
