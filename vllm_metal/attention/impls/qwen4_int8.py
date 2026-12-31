# SPDX-License-Identifier: Apache-2.0
"""Per-row activation quantization for MLX affine prefill projections."""

from functools import cache

import mlx.core as mx

from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.metal import _read_v2_metal_source

_GROUP = 64
# Short tails stay on the original BF16 projection path.
INT8_PREFILL_MIN_ROWS = 65


@cache
def _encoder():
    return mx.fast.metal_kernel(
        name="qwen4_quantize_rows",
        input_names=["x"],
        output_names=["codes", "stats"],
        source=_read_v2_metal_source("qwen4_quantize_rows.metal"),
        compile_options={"math_mode": "safe"},
    )


@cache
def _projector(stage: str = "dense", *, tiled: bool = False):
    inputs = ["codes", "stats", "weights", "scales", "biases"]
    prefix = ""
    outputs = ["out"]
    if stage == "packed_q8":
        prefix = "#define REPACK_Q8 1\n"
    elif stage != "dense":
        prefix = "#define ROUTED 1\n"
        inputs.extend(["tiles", "count"])
    if stage == "gate_up":
        prefix += "#define GATE_UP 1\n"
        inputs.extend(["row_map", "up_w", "up_s", "up_b"])
        outputs = ["out_codes", "out_stats"]
    if tiled:
        prefix += "#define TILED_Q4 1\n"
    return mx.fast.metal_kernel(
        name="qwen4_int8_affine_" + stage + ("_tiled" if tiled else ""),
        input_names=inputs,
        output_names=outputs,
        header=_read_v2_metal_source("qwen4_nax_gemm.metal"),
        source=prefix + _read_v2_metal_source("qwen4_int8_affine.metal"),
    )


def quantize_rows(x: mx.array) -> tuple[mx.array, mx.array]:
    """Return signed codes and FP32 (scale, reconstructed sum) per 64 features."""
    if x.ndim < 2 or not x.size or x.dtype != mx.bfloat16 or x.shape[-1] % _GROUP:
        raise ValueError("Expected nonempty BF16 rows with complete 64-value groups")
    k = x.shape[-1]
    rows = x.size // k
    groups = rows * (k // _GROUP)
    codes, stats = _encoder()(
        inputs=[x],
        grid=(groups * 32, 1, 1),
        threadgroup=(32 * min(8, groups), 1, 1),
        output_shapes=[(rows, k), (rows, k // _GROUP, 2)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return codes, stats


@cache
def _q8_packer():
    return mx.fast.metal_kernel(
        name="qwen4_pack_signed_q8",
        input_names=["weights", "scales", "biases"],
        output_names=["packed", "scale", "bias"],
        source=_read_v2_metal_source("qwen4_pack_signed_q8.metal"),
    )


def _pack_q8(
    weights: mx.array, scales: mx.array, biases: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack signed NAX fragments once per projection, preserving decode buffers."""
    n, words = weights.shape
    width = words * 4
    group = width // scales.shape[1]
    packed, scale, bias = _q8_packer()(
        inputs=[weights, scales, biases],
        template=[("K", width), ("Group", group)],
        grid=(n * (width // _GROUP), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[weights.shape, scales.shape, biases.shape],
        output_dtypes=[weights.dtype, scales.dtype, biases.dtype],
    )
    return packed, scale, bias


def try_int8_prefill(
    ctx: PagedAttentionContext | None,
    x: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group_size: int,
) -> mx.array | None:
    """Use one quantized input across adjacent projections of the same tensor."""
    if (
        ctx is None
        or ctx.num_decode_requests
        or ctx.all_rows_consumed
        or x.ndim != 3
        or x.shape[0] != 1
        or x.shape[1] < INT8_PREFILL_MIN_ROWS
        or x.dtype != mx.bfloat16
        or bits not in (4, 5, 8)
        or group_size not in (64, 128)
        or weights.ndim != 2
        or weights.dtype != mx.uint32
        or scales.dtype != mx.bfloat16
        or biases.dtype != mx.bfloat16
    ):
        return None
    k = x.shape[-1]
    n = weights.shape[0]
    if (
        min(n, k) < 512
        or n % 32
        or k % group_size
        or weights.shape[1] != k // 32 * bits
        or scales.shape != (n, k // group_size)
        or biases.shape != scales.shape
        or mx.default_device() != mx.gpu
        or not mx.metal.is_nax_available()
    ):
        return None
    return project_encoded(
        encoded_input(ctx, x), weights, scales, biases, bits=bits, group_size=group_size
    )


def project_encoded(
    encoded: tuple[mx.array, mx.array],
    weights: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    group_size: int,
) -> mx.array:
    """Project validated group-64 activation codes, including fused producers."""
    codes, stats = encoded
    rows, k = codes.shape
    n = weights.shape[0]
    # Reuse the same Q8 pipeline on short continuations after a long prompt.
    packed = bits == 8
    if packed:
        weights, scales, biases = _pack_q8(weights, scales, biases)
        # Wider outputs amortize weight fetches across more token rows.
        threads = (256 if n > k else 128, 1, 1)
    else:
        threads = (64, 2, 1)
    return _projector("packed_q8" if packed else "dense")(
        inputs=[codes, stats, weights, scales, biases],
        template=[("K", k), ("Group", group_size), ("Bits", bits)],
        grid=(((rows + 15) // 16) * 32, n // 32, 1),
        threadgroup=threads,
        output_shapes=[(1, rows, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def encoded_input(ctx: PagedAttentionContext, x: mx.array) -> tuple[mx.array, mx.array]:
    # The context lives for one forward. Retain the tensor itself to prevent
    # allocator address reuse and keep only the most recent input.
    cached = ctx.qwen4_int8_input
    if cached is None or cached[0] is not x:
        codes, stats = quantize_rows(x)
        ctx.qwen4_int8_input = x, codes, stats
    else:
        _, codes, stats = cached
    return codes, stats


def project_experts(encoded, bank, rows, tiles, *, up=None, tiled=False):
    """Gate/Up gather original inputs. Down consumes their grouped INT8 rows."""
    _, n, packed = bank.weight.shape
    k = packed * 32 // bank.bits
    inputs = [*encoded, bank.weight, bank.scales, bank.biases, *tiles]
    gate = up is not None
    if gate:
        inputs.extend([rows, up.weight, up.scales, up.biases])
    if tiled and (bank.bits != 4 or bank.group_size != _GROUP):
        raise ValueError("NAX lane storage requires 4-bit group-64 experts")
    return _projector("gate_up" if gate else "down", tiled=tiled)(
        inputs=inputs,
        template=[("K", k), ("N", n), ("Group", bank.group_size), ("Bits", bank.bits)],
        grid=(tiles[0].size // 4 * 32, n // 32, 2 if gate else 1),
        threadgroup=(32, 2, 2 if gate else 1),
        output_shapes=[(rows.size, n), (rows.size, n // _GROUP, 2)]
        if gate
        else [(rows.size, 1, n)],
        output_dtypes=[mx.int8, mx.float32] if gate else [mx.bfloat16],
    )
