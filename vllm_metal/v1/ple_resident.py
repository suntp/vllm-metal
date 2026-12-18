# SPDX-License-Identifier: Apache-2.0
"""Resident Qwen4 PLE gathers adapted from oMLX's windowed sharded lookup."""

from __future__ import annotations

from bisect import bisect_right
from functools import cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Three buffers per affine shard, two inputs and two outputs fit Metal's 31 slots.
_SHARD_WINDOW_MAX = 9
_DENSE_DTYPES = (mx.bfloat16, mx.float16, mx.float32)


def _shard_selection(window: int, names: tuple[str, ...]) -> str:
    branches = []
    for index in range(window):
        condition = f"row < offsets[{index + 1}]" if index < window - 1 else "true"
        pointers = " ".join(f"{name} = {name}{index};" for name in names)
        branches.append(
            f"{'if' if index == 0 else 'else if'} ({condition}) "
            f"{{ {pointers} local = row - offsets[{index}]; }}"
        )
    return "\n".join(branches)


@cache
def _shard_gather_kernel(window: int) -> Any:
    names = ("w", "s", "b")
    return mx.fast.metal_kernel(
        name=f"vllm_metal_ple_shard_gather_{window}",
        input_names=[
            "idx",
            "offsets",
            *(f"{n}{k}" for n in names for k in range(window)),
        ],
        output_names=["packed", "sb"],
        source=f"""
        uint n = thread_position_in_grid.x;
        uint rows = threads_per_grid.x;
        int64_t row = idx[n];
        const device uint32_t* w;
        const device T* s;
        const device T* b;
        int64_t local;
        {_shard_selection(window, names)}
        for (int j = 0; j < WORDS; ++j) {{
            packed[n * WORDS + j] = w[local * WORDS + j];
        }}
        for (int g = 0; g < GROUPS; ++g) {{
            sb[n * GROUPS + g] = s[local * GROUPS + g];
            sb[(rows + n) * GROUPS + g] = b[local * GROUPS + g];
        }}
        """,
    )


@cache
def _dense_shard_gather_kernel(window: int) -> Any:
    return mx.fast.metal_kernel(
        name=f"vllm_metal_ple_dense_shard_gather_{window}",
        input_names=["idx", "offsets", *(f"w{k}" for k in range(window))],
        output_names=["out"],
        source=f"""
        uint n = thread_position_in_grid.x;
        int64_t row = idx[n];
        const device T* w;
        int64_t local;
        {_shard_selection(window, ("w",))}
        for (int j = 0; j < DIMS; ++j) {{
            // Match the stock zero-initialized scatter-add, including signed zero.
            out[n * DIMS + j] = T(0) + w[local * DIMS + j];
        }}
        """,
    )


def _buffer_address(array: mx.array) -> int:
    return np.frombuffer(memoryview(array), dtype=np.uint8).ctypes.data


def _bound_rows(array: mx.array) -> mx.array:
    """Bind an alias at the same address without counting an entire PLE shard.

    MLX commits command buffers once bound arrays exceed its element cap. A
    leading view avoids that limit; eight elements keep it a device buffer.
    Evaluation and buffer inspection happen only during installation.
    """
    view = array[: max(1, -(-8 // array.shape[-1]))]
    mx.eval(view)
    if (
        memoryview(view).c_contiguous
        and memoryview(array).c_contiguous
        and _buffer_address(view) == _buffer_address(array)
    ):
        return view
    return array


def _uniform_affine_layout(embedding: nn.Module) -> tuple[int, int] | None:
    shards = embedding.shards
    if not shards or not all(type(shard) is nn.QuantizedEmbedding for shard in shards):
        return None
    first = shards[0]
    if (
        first.mode != "affine"
        or first.weight.ndim != 2
        or first.scales.ndim != 2
        or first.weight.dtype != mx.uint32
        or first.scales.dtype not in _DENSE_DTYPES
    ):
        return None
    words, groups = first.weight.shape[1], first.scales.shape[1]
    if (
        words * 32 != embedding.dims * first.bits
        or groups * first.group_size != embedding.dims
    ):
        return None
    for shard, rows in zip(shards, embedding.shard_sizes, strict=True):
        if (
            shard.weight.shape != (rows, words)
            or shard.scales.shape != (rows, groups)
            or getattr(shard, "biases", None) is None
            or shard.biases.shape != shard.scales.shape
            or (shard.group_size, shard.bits, shard.mode)
            != (first.group_size, first.bits, first.mode)
            or (shard.weight.dtype, shard.scales.dtype, shard.biases.dtype)
            != (mx.uint32, first.scales.dtype, first.scales.dtype)
        ):
            return None
    return words, groups


def _uniform_dense_layout(embedding: nn.Module) -> tuple[str, mx.Dtype] | None:
    shards = embedding.shards
    if not shards or not all(type(shard) is nn.Embedding for shard in shards):
        return None
    dtype = shards[0].weight.dtype
    if dtype not in _DENSE_DTYPES:
        return None
    if any(
        shard.weight.shape != (rows, embedding.dims) or shard.weight.dtype != dtype
        for shard, rows in zip(shards, embedding.shard_sizes, strict=True)
    ):
        return None
    return "dense", dtype


def _window_operands(
    embedding: nn.Module, windows: tuple[tuple[int, int], ...], names: tuple[str, ...]
) -> tuple:
    bound_shards = {}
    operands = {}
    for start, stop in windows:
        if (start, stop) in operands:
            continue
        for index in range(start, stop):
            if index not in bound_shards:
                bound_shards[index] = tuple(
                    _bound_rows(getattr(embedding.shards[index], name))
                    for name in names
                )
        operands[start, stop] = (
            tuple(bound_shards[index] for index in range(start, stop)),
            mx.array(embedding.shard_offsets[start : stop + 1], dtype=mx.int64),
        )
    return tuple(operands[window] for window in windows)


class _HostGather:
    """Read only selected rows through shared memory, without evaluating MLX IDs."""

    def __init__(self, embedding):
        first = embedding.shards[0]
        self.bits = first.bits
        self.group_size = first.group_size
        self.dims = embedding.dims
        self.offsets = embedding.shard_offsets
        self.dtype = first.scales.dtype
        self.shards = [
            tuple(
                np.frombuffer(
                    memoryview(x), dtype=np.uint32 if x.itemsize == 4 else np.uint16
                ).reshape(x.shape)
                for x in (shard.weight, shard.scales, shard.biases)
            )
            for shard in embedding.shards
        ]

    def __call__(self, indices: np.ndarray) -> mx.array:
        rows = indices.reshape(-1)
        if rows.min() < 0 or rows.max() >= self.offsets[-1]:
            raise IndexError("PLE row outside resident table")
        packed, scales, biases = columns = tuple(
            np.empty((rows.size, col.shape[1]), dtype=col.dtype)
            for col in self.shards[0]
        )
        for dst, row in enumerate(rows.tolist()):
            shard = bisect_right(self.offsets, row) - 1
            local = row - self.offsets[shard]
            for column, source in zip(columns, self.shards[shard], strict=True):
                column[dst] = source[local]
        values = mx.dequantize(
            mx.array(packed),
            scales=mx.array(scales).view(self.dtype),
            biases=mx.array(biases).view(self.dtype),
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )
        return values.reshape(*indices.shape, self.dims)


def _windowed_lookup(embedding: nn.Module, indices: mx.array) -> mx.array:
    heads = len(embedding._column_ranges)
    rows = indices.size // heads
    columns = mx.contiguous(indices.reshape(rows, heads).astype(mx.int64).T)
    layout = embedding._window_layout
    if layout[0] == "dense":
        dtype = layout[1]
        gathered = []
        for column, (views, offsets) in enumerate(embedding._window_operands):
            gathered.append(
                _dense_shard_gather_kernel(len(views))(
                    inputs=[columns[column], offsets, *(view[0] for view in views)],
                    template=[("T", dtype), ("DIMS", embedding.dims)],
                    grid=(rows, 1, 1),
                    threadgroup=(min(rows, 64), 1, 1),
                    output_shapes=[(rows, embedding.dims)],
                    output_dtypes=[dtype],
                )[0]
            )
        return mx.stack(gathered, axis=1).reshape(*indices.shape, embedding.dims)

    words, groups = layout
    first = embedding.shards[0]
    packed, scales, biases = [], [], []
    for column, (views, offsets) in enumerate(embedding._window_operands):
        gathered = _shard_gather_kernel(len(views))(
            inputs=[
                columns[column],
                offsets,
                *(view[component] for component in range(3) for view in views),
            ],
            template=[("T", first.scales.dtype), ("WORDS", words), ("GROUPS", groups)],
            grid=(rows, 1, 1),
            threadgroup=(min(rows, 64), 1, 1),
            output_shapes=[(rows, words), (2, rows, groups)],
            output_dtypes=[first.weight.dtype, first.scales.dtype],
        )
        packed.append(gathered[0])
        scales.append(gathered[1][0])
        biases.append(gathered[1][1])
    values = mx.dequantize(
        mx.stack(packed, axis=1).reshape(-1, words),
        scales=mx.stack(scales, axis=1).reshape(-1, groups),
        biases=mx.stack(biases, axis=1).reshape(-1, groups),
        group_size=first.group_size,
        bits=first.bits,
        mode=first.mode,
    )
    return values.reshape(*indices.shape, embedding.dims)


def __getattr__(name: str) -> Any:
    if name != "WindowedShardedEmbedding":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    class WindowedShardedEmbedding(ShardedEmbedding):
        """Use the parent n-gram hash's per-head bounds without reading indices."""

        def __call__(self, indices: mx.array) -> mx.array:
            if (
                not indices.size
                or not indices.ndim
                or indices.shape[-1] != len(self._column_ranges)
                or mx.default_device() != mx.gpu
            ):
                return super().__call__(indices)
            return _windowed_lookup(self, indices)

    globals()[name] = WindowedShardedEmbedding
    return WindowedShardedEmbedding


def install_windowed_ple_lookup(model: Any) -> int:
    """Adopt supported resident tables after loading their final weights.

    Head bounds and shard aliases are evaluated once here, never on lookup.
    The n-gram hash produces in-range IDs by construction; the kernels rely on
    those bounds rather than checking arbitrary IDs on the host.
    """
    from mlx_vlm.models.qwen4_exp.language import ShardedEmbedding

    if not isinstance(model, nn.Module):
        return 0
    count = 0
    for module in model.modules():
        embedding = getattr(module, "ngram_embedding", None)
        if type(embedding) is not ShardedEmbedding or len(embedding.shards) < 2:
            continue
        layout = _uniform_affine_layout(embedding) or _uniform_dense_layout(embedding)
        if layout is None:
            continue
        offsets = getattr(module, "ngram_heads_offsets", None)
        sizes = getattr(module, "ngram_heads_vocab_sizes", None)
        if (
            not isinstance(offsets, mx.array)
            or not isinstance(sizes, mx.array)
            or offsets.ndim != 1
            or sizes.shape != offsets.shape
            or not offsets.size
            or offsets.dtype != mx.int64
            or sizes.dtype != mx.int64
        ):
            continue
        ranges = tuple(
            (low, low + size)
            for low, size in zip(offsets.tolist(), sizes.tolist(), strict=True)
        )
        if any(
            not 0 <= low < high <= embedding.shard_offsets[-1] for low, high in ranges
        ):
            continue
        windows = tuple(
            (
                bisect_right(embedding.shard_offsets, low) - 1,
                bisect_right(embedding.shard_offsets, high - 1),
            )
            for low, high in ranges
        )
        if any(stop - start > _SHARD_WINDOW_MAX for start, stop in windows):
            continue
        names = ("weight",) if layout[0] == "dense" else ("weight", "scales", "biases")
        operands = _window_operands(embedding, windows, names)
        if layout[0] != "dense" and all(
            memoryview(x).c_contiguous
            for shard in embedding.shards
            for x in (shard.weight, shard.scales, shard.biases)
        ):
            object.__setattr__(embedding, "_host_gather", _HostGather(embedding))
        # Keep cached views and metadata out of nn.Module's parameter tree.
        object.__setattr__(embedding, "_column_ranges", ranges)
        object.__setattr__(embedding, "_window_layout", layout)
        object.__setattr__(embedding, "_window_operands", operands)
        windowed_type = globals().get("WindowedShardedEmbedding") or __getattr__(
            "WindowedShardedEmbedding"
        )
        object.__setattr__(embedding, "__class__", windowed_type)
        count += 1
    return count
