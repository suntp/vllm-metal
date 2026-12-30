# SPDX-License-Identifier: Apache-2.0
"""Packed sliding attention for a full DFlash2 history and a short causal tail."""

from functools import cache

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source, get_ops

# The model has a 2,048-token window and an eight-position draft block.
# One uncommitted block fits beyond the active history, so a canceled
# verification never overwrites any visible key or value.
WINDOW = 2048
CAPACITY = WINDOW + 8


def _partitions(cores, batch, steps, heads):
    from vllm_metal.attention.impls.qsa_nax import _verify_parts

    return max(8, _verify_parts(cores, batch * steps // 2, heads))


@cache
def _destinations():
    return mx.fast.metal_kernel(
        name="dflash2_history_slots",
        input_names=["origins", "bounds"],
        output_names=["slots"],
        source="""
        uint j=thread_position_in_grid.x;
        uint rows=uint(bounds[origins_shape[0]]);
        uint t=j%rows, bank=j/rows;
        uint lane=0;
        while (lane+1<origins_shape[0] && t>=uint(bounds[lane+1])) ++lane;
        uint pos=uint(origins[lane])+Window+t-uint(bounds[lane]);
        if (pos>=Capacity) pos-=Capacity;
        slots[j]=int(((bank/4*origins_shape[0]+lane)*4+bank%4)*Capacity+pos);
        """,
    )


def reserve(past):
    """A new batch owns a private allocation, even for a shared prefix."""
    return mx.pad(
        mx.stack(past, axis=1), [(0, 0)] * 3 + [(0, CAPACITY - WINDOW), (0, 0)]
    )


def append(bank, fresh, origins, starts):
    """Scatter [layer, head, candidate, channel] into each lane's spare rows."""
    if (
        fresh.shape != (5, 4, starts[-1], 128)
        or bank.shape != (5, len(starts) - 1, 4, CAPACITY, 128)
        or origins.shape != (len(starts) - 1,)
        or starts[0] != 0
        or any(
            not 0 < b - a <= CAPACITY - WINDOW
            for a, b in zip(starts[:-1], starts[1:], strict=True)
        )
    ):
        raise ValueError("Invalid DFlash2 history update")
    count = fresh.size // 128
    slots = _destinations()(
        inputs=[origins, mx.array(starts, mx.int32)],
        template=[("Window", WINDOW), ("Capacity", CAPACITY)],
        grid=(count, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(count,)],
        output_dtypes=[mx.int32],
    )[0]
    updated = get_ops().gdn_state_scatter(
        bank.reshape(-1, 128), mx.contiguous(fresh.reshape(-1, 128)), slots
    )
    return updated.reshape(bank.shape)


def logical_history(bank, lane, start):
    """Lazy fallback for a lane that leaves or changes its batch order."""
    end = start + WINDOW
    if end <= CAPACITY:
        return bank[:, lane, :, start:end]
    return mx.concatenate(
        [bank[:, lane, :, start:], bank[:, lane, :, : end - CAPACITY]], axis=2
    )


@cache
def _kernels(rotated=False):
    return (
        mx.fast.metal_kernel(
            name="dflash2_rotating_window" if rotated else "dflash2_window",
            input_names=["q", "hist", "layer_index"] + (["origins"] if rotated else []),
            output_names=["part"],
            header=_read_v2_metal_source("nax_attention_common.metal"),
            source=("#define ROTATED 1\n" if rotated else "")
            + _read_v2_metal_source("dflash2_window.metal"),
        ),
        mx.fast.metal_kernel(
            name="dflash2_window_reduce",
            input_names=["part", "q", "k", "v"],
            output_names=["out"],
            source=_read_v2_metal_source("dflash2_window_reduce.metal"),
        ),
    )


@cache
def _qkv_kernel():
    return mx.fast.metal_kernel(
        name="dflash2_qkv_prepare",
        input_names=["raw", "qnorm", "knorm", "cosine", "sine"],
        output_names=["q", "k", "v"],
        source=_read_v2_metal_source("dflash2_qkv.metal"),
    )


def prepare_qkv(x, qnorm, knorm, cosine, sine):
    batch, n, dim = x.shape
    if (
        dim != 20 * 128
        or x.dtype != mx.bfloat16
        or any(a.shape != (128,) or a.dtype != x.dtype for a in (qnorm, knorm))
        or any(
            a.shape != (batch, 1, n, 64) or a.dtype != mx.float32
            for a in (cosine, sine)
        )
    ):
        raise ValueError("Invalid DFlash2 normalization inputs")
    return _qkv_kernel()(
        inputs=[x, qnorm, knorm, cosine, sine],
        template=[("T", n)],
        grid=(32 * 20 * batch * n, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, h, n, 128) for h in (16, 2, 2)],
        output_dtypes=[x.dtype] * 3,
    )


def sliding(q, k, v, history, origins=None, *, layer: int = 0):
    """Return contiguous [batch, step, head, channel] for the output projection."""
    batch, heads, steps, width = q.shape
    # Slicing the layer inside mx.compile can gather the whole layer even
    # though the attention kernel only needs to read it. Bind the bank once
    # and pass a scalar offset, shared by every thread in this dispatch.
    if history.ndim == 4:
        history = history[None]
    rotated = origins is not None
    capacity = CAPACITY if rotated else WINDOW
    if (
        heads != 16
        or width != 128
        or not 2 <= steps <= 16
        or steps % 2
        or k.shape != v.shape
        or k.shape != (batch, 2, steps, width)
        or history.ndim != 5
        or history.shape[1:] != (batch, 4, capacity, width)
        or not 0 <= layer < history.shape[0]
        or (rotated and (origins.shape != (batch,) or origins.dtype != mx.int32))
        or any(x.dtype != mx.bfloat16 for x in (q, k, v, history))
    ):
        raise ValueError("Invalid DFlash2 packed window")
    tiled, merge = _kernels(rotated)
    # A pair of draft positions and its shared KV head occupy one SIMD
    # group. Use the target's split policy on these packed groups. Keep
    # at least the original eight partitions as the batch grows.
    partitions = _partitions(
        get_ops().detected_gpu_core_count(), batch, steps, k.shape[1]
    )
    span = WINDOW // partitions
    template = [("Span", span), ("T", steps), ("P", partitions)]
    # Store four aligned FP32 scalars after the 128 weighted values.
    rows = batch * heads * steps
    partial = tiled(
        inputs=[q, history, mx.array(layer, mx.uint32)]
        + ([origins] if rotated else []),
        template=[*template, ("Capacity", capacity)],
        grid=(32, partitions, rows // 16),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, partitions, width + 4)],
        output_dtypes=[mx.float32],
    )[0]
    return merge(
        inputs=[partial, q, k, v],
        template=template,
        grid=(32 * rows, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, steps, heads, width)],
        output_dtypes=[q.dtype],
    )[0]
