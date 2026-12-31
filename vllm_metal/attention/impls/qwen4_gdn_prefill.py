# SPDX-License-Identifier: Apache-2.0
"""Qwen4 affine8 prompt projections and independent aligned recurrent scans."""

from functools import cache

import mlx.core as mx
from mlx import nn
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNormGated
from vllm.logger import init_logger

from vllm_metal import envs
from vllm_metal.attention.context import get_context
from vllm_metal.metal import _read_v2_metal_source, get_ops

from .qwen4_decode_input import gdn_prefill_bank
from .qwen4_int8 import project_encoded, try_int8_prefill
from .qwen4_moe import has_affine_weights
from .qwen4_prefill import _PrefillLinear

logger = init_logger(__name__)


@cache
def _prepare():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_wide_prepare",
        input_names=[
            "packed",
            "history",
            "weights",
            "a_log",
            "dt",
        ],
        output_names=["blocks", "v", "carry", "decay", "beta"],
        header=_read_v2_metal_source("qwen4_gdn_common.metal")
        + "\n"
        + _read_v2_metal_source("qwen4_gdn_gates.metal"),
        source="""
        const uint head = thread_position_in_grid.x / 32;
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y;
        const uint n = packed_shape[1] / history_shape[0];
        const uint seq = row / n;
        bfloat activation[4];
        gdn_conv_l2<bfloat,16,32,false,12352>(
            packed,history,weights,carry,activation,seq,seq*n,n,row-seq*n,head,lane,seq*3*8192,true);
        // Layout consumed directly by the 16-row NAX recurrence.
        const uint offset = ((row / 16 * 16 + head%16) * 32 +
                             (head < 16 ? 16 : 0) + row%16) * 128 + lane*4;
        #pragma unroll
        for(int i=0;i<4;++i) {
            if(head<32) blocks[offset+i]=activation[i];
            else v[(row*32+head-32)*128+lane*4+i]=activation[i];
        }
        if(head<32){
            const auto ab=float2(packed[row*12352+12288+head],packed[row*12352+12320+head]);
            if(lane==0){
                const auto gates=gdn_gates(bfloat(ab.x),bfloat(ab.y),dt[head],a_log[head]);
                decay[row*32+head]=gates.x;
                beta[row*32+head]=bfloat(gates.y);
            }
        }
        """,
    )


@cache
def _gate():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_wide_gate",
        input_names=["y", "packed", "weight", "eps"],
        output_names=["out"],
        header=_read_v2_metal_source("qwen4_gdn_common.metal"),
        source="""
        const uint channel = thread_index_in_simdgroup * 4;
        const uint column = thread_position_in_grid.x * 4;
        const uint row = thread_position_in_grid.y;
        gdn_norm_gate<bfloat>(y+row*4096+column,packed+row*12352+8192+column,
            weight,out+row*4096+column,float(eps),channel);
        """,
    )


@cache
def _gate_int8():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_int8_gate",
        input_names=["y", "packed", "weight", "eps"],
        output_names=["codes", "stats"],
        header=_read_v2_metal_source("qwen4_gdn_common.metal"),
        source=_read_v2_metal_source("qwen4_gdn_gate_int8.metal"),
    )


def _encode_gated(y, packed, weight, eps):
    n = y.shape[1]
    codes, stats = _gate_int8()(
        inputs=[y, packed, weight, mx.array(eps, mx.float32)],
        grid=(1024, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, 4096), (n, 64, 2)],
        output_dtypes=[mx.int8, mx.float32],
    )
    return codes, stats


def _project_gated(inner, y, packed, int8):
    proj = inner.out_proj
    if (
        int8
        and type(proj) is _PrefillLinear
        and type(linear := proj.inner) is nn.QuantizedLinear
        and not linear.training
        and has_affine_weights(linear, (2048, 4096), bits=8, group_size=64)
    ):
        encoded = _encode_gated(y, packed, inner.norm.weight, inner.norm.eps)
        logger.info_once("Qwen4 fused GDN gate and INT8 prefill active")
        return project_encoded(
            encoded, linear.weight, linear.scales, linear.biases, bits=8, group_size=64
        )
    return proj(_normalize(y, packed, inner.norm.weight, inner.norm.eps))


def _checkpoint_layout(checkpoints, active, width, group):
    """Map each scan plane's live state and matching interior cuts to private slots."""
    cuts: list[list[int]] = [[] for _ in active]
    targets = [[slot] for slot in active]
    slots: list[int] = []
    for row, offset, groups in checkpoints:
        dst = groups[group]
        if (
            not 0 <= row < len(active)
            or dst in active
            or dst in slots
            or not 0 < offset < width
            or offset % 16
            or (cuts[row] and offset <= cuts[row][-1])
        ):
            if len(active) == 1:
                raise RuntimeError("Invalid GDN checkpoint location")
            return None
        cuts[row].append(offset)
        targets[row].append(dst)
        slots.append(dst)
    if any(other != cuts[0] for other in cuts[1:]):
        return None
    # Conv rows follow the caller's order. Recurrent rows follow grid planes.
    return cuts[0], slots, [slot for plane in targets for slot in plane]


def try_wide_prefill(wrapper, state):
    inner = wrapper._inner
    x = state.x
    n = state.total_tokens
    batch = state.num_requests
    width, remainder = divmod(n, batch)
    # Each Metal grid plane must own a complete sequence of 16-row
    # tiles. Keep unequal spans on the variable-length implementation.
    if batch > 1 and (
        remainder
        or width == 0
        or len(set(state.slot_ids)) != batch
        or state.cu_seqlens != list(range(0, n + 1, width))
    ):
        return None
    # Each prompt must independently clear MLX's split-K boundary.
    # The 64 gate columns are part of the BF16 matrix projection, so
    # rounding can differ from the singleton QMV used in decode.
    output_tiles = ((width + 63) // 64) * (2048 // 64)
    if (
        2 * output_tiles <= 256
        or width % 16 != 0
        or x.shape != (1, n, 2048)
        or x.dtype != mx.bfloat16
        or inner.training
        or type(inner.norm) is not Qwen4ExpRMSNormGated
        or inner.norm.activation != "sigmoid"
        or (inner.num_k_heads, inner.num_v_heads, inner.head_k_dim, inner.head_v_dim)
        != (16, 32, 128, 128)
        or type(inner.conv1d) is not nn.Conv1d
        or inner.conv_kernel_size != 4
        or inner.conv1d.weight.shape != (8192, 4, 1)
        or getattr(inner.conv1d, "bias", None) is not None
        or inner.norm.weight.shape != (128,)
        or inner.dt_bias.shape != inner.A_log.shape
        or inner.dt_bias.shape != (32,)
        or not all(
            v.dtype == mx.bfloat16
            for v in (inner.conv1d.weight, inner.norm.weight, inner.dt_bias)
        )
        or inner.A_log.dtype not in (mx.bfloat16, mx.float32)
        or getattr(inner, "sharding_group", None) is not None
        or envs.VLLM_METAL_DISABLE_NAX
        or not envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK
        or mx.default_device() != mx.gpu
        or not get_ops().nax_supported()
    ):
        return None
    owner = wrapper._gdn_state_cache
    idx = wrapper._gdn_cache_idx
    if (
        owner.dtype != x.dtype
        or owner.recurrent_states[idx].dtype != mx.float32
        or owner.conv_states[idx].shape[1:] != (3, 8192)
        or owner.recurrent_states[idx].shape[1:] != (32, 128, 128)
    ):
        return None
    bank = gdn_prefill_bank(inner)
    if bank is None or bank.cuts != [8192, 12288, 12320]:
        return None
    ctx = get_context()
    checkpoints = ctx.prompt_checkpoints if ctx else ()
    if checkpoints:
        layout = _checkpoint_layout(
            checkpoints, state.slot_ids, width, owner.layer_group_ordinal(idx)
        )
        if layout is None:
            return None
        stops, slots, destinations = layout
    else:
        stops = ()
    packed = None
    if envs.VLLM_METAL_INT8_PREFILL:
        packed = try_int8_prefill(ctx, x, *bank.arrays, group_size=64, bits=8)
    int8 = packed is not None
    if packed is None:
        packed = mx.quantized_matmul(x, *bank.arrays, group_size=64, bits=8)
    owner.apply_pending_conv_state(idx)
    ids = mx.array(state.slot_ids, mx.int32)
    src = slice(state.slot_ids[0], state.slot_ids[0] + 1) if batch == 1 else ids
    history = owner.conv_states[idx][src]
    blocks, v, carry, g, beta = _prework(
        packed,
        history,
        inner.conv1d.weight,
        inner.A_log,
        inner.dt_bias,
    )
    owner.set_pending_conv_state(idx, state.slot_ids, carry)
    owner.apply_pending_recurrent_state(idx)
    initial = owner.recurrent_states[idx][src]

    y, states = _run_blocks(blocks, v, g, beta, initial, n, stops)
    if checkpoints:
        rows = [
            packed[:, row * width + stop - 3 : row * width + stop, :8192]
            for row, stop, _ in checkpoints
        ]
        owner.write_conv_rows(
            idx, mx.contiguous(mx.concatenate(rows)), mx.array(slots, mx.int32)
        )
        ids = mx.array(destinations, mx.int32)
    owner.write_recurrent_rows(idx, states, ids)
    logger.info_once("Qwen4 GDN block prefill active")
    out = _project_gated(inner, y, packed, int8)
    if envs.VLLM_METAL_QWEN4_STAGED_SUBMIT:
        mx.async_eval(out, carry, states)
    return out


@cache
def _scans():
    hdr = _read_v2_metal_source("qwen4_gdn_blocks.metal")
    solve = mx.fast.metal_kernel(
        name="q4_gdn_precompute",
        input_names=["blocks", "decay", "beta", "rows"],
        output_names=["solutions"],
        header=hdr,
        source="""
    threadgroup float4 products[2][16][4];
    uint n=rows[0];
    gdn_solve_blocks<16,32>(blocks,blocks+((n-1)/16)*65536,decay,beta,
        (device GDNBlockSolution*)solutions,n,products,threadgroup_position_in_grid.xy,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    """,
    )
    scan = mx.fast.metal_kernel(
        name="q4_gdn_scan",
        input_names=["blocks", "solutions", "v", "state_in", "rows"],
        output_names=["output", "state_out"],
        header=hdr,
        source="""
    uint seq=thread_position_in_grid.z;
    uint n=rows[0]/state_in_shape[0];
    uint start=seq*n;
    uint idx=thread_position_in_grid.x/32;
    uint hv=idx/8;
    auto first=blocks+start*4096+hv/2*4096;
    gdn_scan_blocks<32,float>(first,65536,first+((n-1)/16)*65536,
        (device const GDNBlockSolution*)solutions+start/16*32+hv,32,
        v+start*4096,state_in+seq*32*128*128,
        state_out+seq*(rows_shape[0]-1)*32*128*128,output+start*4096,n,hv,idx%8*16,thread_index_in_simdgroup,rows+1);
    """,
    )
    return solve, scan


def _run_blocks(blocks, v, g, b, initial, n, checkpoints=()):
    solve, scan = _scans()
    rows = mx.array([n, *checkpoints, 0], mx.int32)
    sol = solve(
        inputs=[blocks, g, b, rows],
        grid=(64 * 16, n // 16, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n // 16, 32, 564)],
        output_dtypes=[mx.float32],
    )[0]
    out, state = scan(
        inputs=[blocks, sol, v, initial, rows],
        grid=(8192, 1, initial.shape[0]),
        threadgroup=(64, 1, 1),
        output_shapes=[
            (1, n, 32, 128),
            (initial.shape[0] * (1 + len(checkpoints)), 32, 128, 128),
        ],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return out, state


def _prework(packed, history, weights, a_log, dt_bias):
    n = packed.shape[1]
    return _prepare()(
        inputs=[
            packed,
            history,
            weights,
            a_log,
            dt_bias,
        ],
        grid=(2048, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n // 16, 16, 32, 128)]
        + [(1, n, 32, 128), (history.shape[0], 3, 8192), (1, n, 32), (1, n, 32)],
        output_dtypes=[packed.dtype] * 3 + [mx.float32, packed.dtype],
    )


def _normalize(y, packed, weight, eps):
    n = y.shape[1]
    (hidden,) = _gate()(
        inputs=[y, packed, weight, mx.array(eps, mx.float32)],
        grid=(1024, n, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, n, 4096)],
        output_dtypes=[y.dtype],
    )

    return hidden


def warm_block_scan(layer, state, history):
    if (
        envs.VLLM_METAL_DISABLE_NAX
        or not envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK
        or not get_ops().nax_supported()
    ):
        return
    n = 16

    def zeros(*shape):
        return mx.zeros(shape, mx.bfloat16)

    packed = zeros(1, n, 12352)
    blocks, v, carry, g, beta = _prework(
        packed,
        history,
        layer.conv1d.weight,
        zeros(32),
        zeros(32),
    )
    y, update = _run_blocks(blocks, v, g, beta, state, n)
    mx.eval(_normalize(y, packed, layer.norm.weight, layer.norm.eps), update, carry)
