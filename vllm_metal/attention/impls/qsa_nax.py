# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 oMLX contributors
# Adapted from oMLX's Qwen4 QSA NAX kernel (jundot/omlx#4020).
"""Tensor-unit attention over selected QSA blocks in a single request."""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from vllm_metal import envs
from vllm_metal.attention.impls.qsa_paged_decode import merge_paged_partials
from vllm_metal.metal import _read_v2_metal_source, get_ops

logger = logging.getLogger(__name__)

_TOPK = 512
_HEAD_DIM = 256
_KV_HEADS = 2
_GQA = 8
_nax_ready: bool | None = None
_union_ready: bool | None = None

_ATTN_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

_GEOMETRY = r"""
    // Grid: (query, KV head); 2 simdgroups: sg = which 128-dim half of D.
    // Tensor-unit fragments (MLX NAX layout): each lane holds rows (fm, fm + 8)
    // x columns (fn .. fn + 3) of a 16x16 fragment. Rows are the GQA heads of
    // one KV head (rows GQA..15 idle); columns of S are keys.
    constexpr int D = 256;
    constexpr int TDH = 8;      // 16-wide head-dim fragments per half
    constexpr int SB = 8;       // blocks (4 tokens each) per step: 32 keys
    constexpr int PV_K = 32;
    // Lift the probabilities into the normal FP16 range before splitting.
    // The power-of-two factor cancels in the final normalization.
    constexpr float PV_SCALE = 16384.0f;
    using PT = half;
    threadgroup float xchg[2][8 * 32];

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;

"""

_PREFILL_INPUT = r"""
    const int kL = params[0] + tq + 1;
    constexpr int first_step = 0, step_stride = 1;
    constexpr int table_start = 0;
"""

_VERIFY_INPUT = r"""
    const int kL = ends[tq];
    const int first_step = int(threadgroup_position_in_grid.z);
    constexpr int step_stride = PARTS;
    const int table_start = tq * pages_shape[1];
"""

_ATTENTION = r"""
    // Each query sees exactly 512 complete blocks and its own 0..3 token tail.
    const int complete = kL >> 2;
    constexpr int nsel = TOPK;
    const int ntail = kL & 3;
    const int U = nsel + int(ntail != 0);
    const int nsteps = (U + SB - 1) / SB;
    const float score_scale = scale[0];
    const short fcol = 2 * fn;
    const device bfloat* kb = bank + kvh * bank_strides[2] + dh * 128 + fcol;
    auto row_address = [&](int token) -> const device bfloat* {
#ifdef TREE_PATH
        int past = ancestor[tq*17];
#ifdef LOCAL_TREE
        if(token>=past) return recent+ulong(ancestor[tq*17+1+token-past])*1024+kvh*512+dh*128+fcol;
#else
        if (token >= past) token = ancestor[tq*17+1+token-past];
#endif
#endif
        constexpr int page_rows = PageRows;
        const int page = pages[table_start + token / page_rows];
        return kb+ulong(page) * bank_strides[0] + ulong(token % page_rows) * bank_strides[1];
    };

    static_assert(GQA == 8, "Only the low half of each NAX fragment is live");
    const int h0 = kvh * GQA + fm;

    // Strides (elements): q [1, H, Lq, D], k/v [1, KVH, kL, D]; the last dim is
    // contiguous and rows are 16-byte aligned. Head dims are permuted per lane:
    // fragment pair (2j, 2j + 1) covers the 8 contiguous dims 32 j + 2 fn .. + 7
    // (the first four in fragment 2j) of Q/K and of V/O, so one 16-byte load
    // feeds both fragments. Q and K share the permutation (only the Q K^T
    // summation order changes); O undoes V's at the store.
    const int64_t sqh = q_strides[1], sql = q_strides[2];
    const device bfloat* qp0 = (const device bfloat*)q + h0 * sqh + tq * sql + dh * 128 + fcol;
    const device int* blk = sel + size_t(tq) * TOPK;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    // Cooperative tensors: element 8 c + i is element i of the c-th 16x16
    // fragment along K (left) / along (K, N) (right) / along N (destination).
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    // Each lane owns four live channels in each 16-column half. Retain
    // eight FP32 values across steps, leaving the MMA padding ephemeral.
    float4 numerator[TDH];
    UNROLL for (short j = 0; j < TDH; ++j) numerator[j] = float4(0.0f);
    float max_s = -FLT_MAX;
    float sum_s = 0.0f;

#ifdef VERIFY_PAGES
    // Step metadata, prefetched one step ahead: the block of each key row this
    // lane loads (keys 16 (r / 2) + fm + 8 (r % 2) -> slot key / 4) and the
    // number of visible tokens of this lane's S column block (slot 4 f + fn / 4).
    auto blk_at = [&](int u) -> int { return u < nsel ? clamp(blk[u], 0, complete - 1) : complete; };
    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
        nrow_b[r] = u < U ? blk_at(u) : 0;
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + 4 * f + (fn >> 2);
        ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      }
    };
    fetch(first_step * SB);

    for (int step = first_step; step < nsteps; step += step_stride) {
      // The tail block can extend up to three rows past kL: those keys are
      // masked, but P = 0 must never meet unwritten V (0 * NaN = NaN), so
      // they re-read the last valid row instead.
      const device bfloat *krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        krow[r] = row_address(min(nrow_b[r] * 4 + (fm & 3), kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + step_stride < nsteps) {
        fetch((step + step_stride) * SB);
      }

#else
    // Every selected four-token block is complete. Separate the at most
    // three causal tail rows so no bounds branch is needed inside the loop.
    auto consume = [&](const device bfloat *thread *krow, int2 nvis) __attribute__((always_inline)) {
#endif
      // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) {
        s_ct[i] = 0.0f;
      }
      UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
        const vec<bfloat, 8> qa = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
        const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)((krow[0] + 32 * jj));
        const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)((krow[1] + 32 * jj));
        const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)((krow[2] + 32 * jj));
        const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)((krow[3] + 32 * jj));
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j];
          qa_ct[4 + j] = bfloat(0);
          qa_ct[8 + j] = qa[4 + j];
          qa_ct[12 + j] = bfloat(0);
          kb_ct[j] = a0[j];
          kb_ct[4 + j] = a1[j];
          kb_ct[8 + j] = a2[j];
          kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j];
          kb_ct[20 + j] = a1[4 + j];
          kb_ct[24 + j] = a2[4 + j];
          kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }
      // Exchange both 16-key fragments together. Each SIMD group owns
      // half the head dimension, so both need the complete dot product.
      float4 s[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          s[f][j] = s_ct[8 * f + j];
          xchg[dh][lane * 8 + 4 * f + j] = s[f][j];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          s[f][j] += xchg[1 - dh][lane * 8 + 4 * f + j];
          s[f][j] = j < nvis[f] ? s[f][j] * score_scale : -INFINITY;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float m = -INFINITY;
      UNROLL for (short f = 0; f < 2; ++f) {
        m = max(m, max(max(s[f][0], s[f][1]), max(s[f][2], s[f][3])));
      }
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      const float new_max = max(max_s, m);
      float rs = 0.0f;
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          s[f][j] = fast::exp(s[f][j] - new_max);
          rs += s[f][j];
        }
      }
      rs += simd_shuffle_xor(rs, ushort(1));
      rs += simd_shuffle_xor(rs, ushort(8));
      const float factor = fast::exp(max_s - new_max);
      max_s = new_max;
      sum_s = sum_s * factor + rs;
      if (simd_any(factor != 1.0f)) {
        UNROLL for (short j = 0; j < TDH; ++j) numerator[j] *= factor;
      }
#ifdef VERIFY_PAGES
      // Pack the two FP16 pieces of each probability along K for one MMA.
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short i = 0; i < 4; ++i) {
          const float scaled = s[f][i] * PV_SCALE;
          const half hi = half(scaled);
          pa_ct[i] = hi;
          pa_ct[4 + i] = half(0);
          pa_ct[8 + i] = half(scaled - float(hi));
          pa_ct[12 + i] = half(0);
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(D + (krow[2 * f] + 16 * id));
          const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(D + (krow[2 * f + 1] + 16 * id));
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j];
            vb_ct[4 + j] = rb[j];
            vb_ct[8 + j] = ra[4 + j];
            vb_ct[12 + j] = rb[4 + j];
            vb_ct[16 + j] = ra[j];
            vb_ct[20 + j] = rb[j];
            vb_ct[24 + j] = ra[4 + j];
            vb_ct[28 + j] = rb[4 + j];
          }
          auto tile = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
          UNROLL for (short j = 0; j < 16; ++j) tile[j] = 0.0f;
          pv_op.run(pa_ct, vb_ct, tile);
          UNROLL for (short j = 0; j < 4; ++j) {
            numerator[id][j] += tile[j];
            numerator[id + 1][j] += tile[8 + j];
          }
        }
      }
#else

      // Reuse each 32x32 V tile for the high and low halves of all eight
      // query heads. Output rows 8..15 carry the residuals of rows 0..7.
      UNROLL for(short f=0;f<2;++f){
        UNROLL for(short j=0;j<4;++j){
          const float scaled=s[f][j]*PV_SCALE;
          const half hi=half(scaled);
          pa_ct[8*f+j]=hi;
          pa_ct[8*f+4+j]=half(scaled-float(hi));
        }
      }
      UNROLL for (short id=0;id<TDH;id+=2){
        UNROLL for(short r=0;r<4;++r){
          const vec<bfloat,8> v=*(const device vec<bfloat,8>*)(D+krow[r]+16*id);
          UNROLL for(short j=0;j<4;++j){
            vb_ct[16*(r/2)+4*(r%2)+j]=v[j];
            vb_ct[16*(r/2)+4*(r%2)+8+j]=v[4+j];
          }
        }
        auto tile=pv_op.template get_destination_cooperative_tensor<pa_t,vb_t,float>();
        UNROLL for(short j=0;j<16;++j)tile[j]=0.0f;
        pv_op.run(pa_ct,vb_ct,tile);
        UNROLL for(short j=0;j<4;++j){
          numerator[id][j]+=tile[j]+tile[j+4];
          numerator[id+1][j]+=tile[j+8]+tile[j+12];
        }
      }
#endif
#ifndef VERIFY_PAGES
    };
    const device bfloat *krow[4];
    UNROLL for (short r=0; r<4; ++r) {
        const int j=(16*(r>>1)+fm+8*(r&1))>>2;
        krow[r]=row_address(clamp(blk[j],0,complete-1)*4+(fm&3));
    }
    for (int step=0;step<TOPK/SB;++step) {
        const device bfloat *next[4];
        UNROLL for(short r=0;r<4;++r){
            const int j=(16*(r>>1)+fm+8*(r&1))>>2;
            const int next_id=blk[((step+1)*SB+j)%TOPK];
            next[r]=row_address(clamp(next_id,0,complete-1)*4+(fm&3));
        }
        consume(krow,int2(4));
        UNROLL for (short r=0; r<4; ++r) krow[r]=next[r];
    }
    if(ntail) {
        // Only the first fragment has live tokens. Masked values still
        // have to come from initialized storage, even for a zero weight.
        UNROLL for(short r=0;r<4;++r)
            krow[r]=row_address(min(complete*4+(fm&3),kL-1));
        consume(krow,int2(fn==0?ntail:0,0));
#endif
    }
    const size_t head = size_t(tq) * (2 * GQA) + h0;
"""

_PREFILL_OUTPUT = r"""
      const float rr = 1.0f / (sum_s * PV_SCALE);
      using Output = bfloat;
      device Output* o = out + head * D + dh * 128 + fcol;
"""

_VERIFY_OUTPUT = r"""
      // Merge unnormalized FP32 partials with the existing paged reducer.
      const float rr = 1.0f / PV_SCALE;
      const size_t row = head * PARTS + first_step;
      if (dh == 0 && fn == 0) {
        stats[2 * row] = max_s;
        stats[2 * row + 1] = sum_s;
      }
      using Output = float;
      device Output* o = partials + row * D + dh * 128 + fcol;
"""

_STORE = r"""
    UNROLL for (short id = 0; id < TDH; id += 2) {
      vec<Output, 8> w;
      UNROLL for (short j = 0; j < 4; ++j) {
        w[j] = Output(numerator[id][j] * rr);
        w[4 + j] = Output(numerator[id + 1][j] * rr);
      }
      *(device vec<Output, 8>*)(o + 16 * id) = w;
    }
"""


@cache
def _nax_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_qsa_nax_prefill",
        input_names=["q", "bank", "pages", "sel", "params", "scale"],
        output_names=["out"],
        source=_GEOMETRY + _PREFILL_INPUT + _ATTENTION + _PREFILL_OUTPUT + _STORE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


@cache
def _union_kernels():
    merge = mx.fast.metal_kernel(
        name="qwen4_qsa_union_list",
        input_names=["sel", "params", "pages"],
        output_names=["packed", "sizes"],
        source=_read_v2_metal_source("qwen4_qsa_union_list.metal"),
    )
    attend = mx.fast.metal_kernel(
        name="qwen4_qsa_union_attend",
        input_names=["q", "bank", "packed", "sizes", "params", "scale"],
        output_names=["out"],
        source=_read_v2_metal_source("qwen4_qsa_union_attend.metal"),
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )
    return merge, attend


def _union_prefill(
    queries: mx.array,
    bank: mx.array,
    pages: mx.array,
    selected: mx.array,
    q_offset: int,
    scale: float,
) -> mx.array | None:
    """Pair consecutive positions of this request only. Keep all counts on GPU."""
    global _union_ready  # noqa: PLW0603
    length = queries.shape[2]
    # Each entry uses six bits for visibility and 26 for a physical block.
    if (
        length < 2
        or bank.shape[1] % 4
        or bank.shape[0] * bank.shape[1] > 1 << 28
        or _union_ready is False
    ):
        return None

    pairs = (length + 1) // 2
    tile = 32  # Eight SIMD groups score four blocks each.
    capacity = 2 * _TOPK + tile  # Disjoint lists plus a padded causal tail.
    params = mx.array([q_offset], dtype=mx.int32)
    layout = [("PageRows", bank.shape[1]), ("Capacity", capacity)]
    try:
        merge, attend = _union_kernels()
        packed, sizes = merge(
            inputs=[selected, params, pages],
            template=[*layout, ("TopK", _TOPK), ("TileBlocks", tile)],
            grid=(_TOPK * pairs, 1, 1),
            threadgroup=(_TOPK, 1, 1),
            output_shapes=[(pairs, capacity), (pairs,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        (out,) = attend(
            inputs=[
                queries,
                bank,
                packed,
                sizes,
                params,
                mx.array([scale], dtype=mx.float32),
            ],
            template=layout,
            grid=(256 * pairs, _KV_HEADS, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, length, _KV_HEADS * _GQA, _HEAD_DIM)],
            output_dtypes=[queries.dtype],
        )
        if _union_ready is None:
            mx.eval(out)
            _union_ready = True
            logger.info(
                "Qwen4 BF16 QSA prefill is sharing selected KV blocks across query pairs"
            )
        return out
    except RuntimeError:
        if _union_ready is not None:
            raise
        logger.warning(
            "Qwen4 paired QSA unavailable, using single-query NAX", exc_info=True
        )
        _union_ready = False
        return None


def try_qsa_nax_prefill(
    queries: mx.array,
    bank: mx.array,
    pages: mx.array,
    block_indices: mx.array,
    *,
    q_offset: int,
    scale: float,
    block_size: int,
    indices_in_position_order: bool = False,
) -> mx.array | None:
    """Attend over the selected blocks and causal tail of a paged Qwen4 row.

    The cache supplies an aligned packed K/V view and validated physical
    page IDs relative to that view. All queries share one logical page table.
    Scores and the online softmax use FP32. P @ V uses two power-of-two
    scaled FP16 pieces and accumulates in FP32.
    """
    global _nax_ready  # noqa: PLW0603

    length = queries.shape[2]
    key_length = q_offset + length
    if (
        not envs.VLLM_METAL_QWEN4_QSA_NAX
        or _nax_ready is False
        or envs.VLLM_METAL_DISABLE_NAX
        or block_size != 4
        or length <= 0
        or queries.shape != (1, _KV_HEADS * _GQA, length, _HEAD_DIM)
        or bank.ndim != 4
        or bank.shape[2:] != (_KV_HEADS, 2 * _HEAD_DIM)
        or bank.shape[1] <= 0
        or pages.ndim != 1
        or pages.dtype != mx.int32
        or pages.size * bank.shape[1] < key_length
        or queries.dtype != mx.bfloat16
        or bank.dtype != mx.bfloat16
        or block_indices.shape != (1, length, _TOPK)
        or q_offset < _TOPK * block_size - 1
        or mx.default_device() != mx.gpu
    ):
        return None
    if _nax_ready is None and not get_ops().nax_supported():
        _nax_ready = False
        return None

    # Radix selection already emits chronological block IDs.
    selected = block_indices.astype(mx.int32)
    if not indices_in_position_order:
        selected = mx.sort(selected, axis=-1)
    selected = mx.contiguous(selected)
    pages = mx.contiguous(pages)
    paired = _union_prefill(queries, bank, pages, selected, q_offset, scale)
    if paired is not None:
        return paired.transpose(0, 2, 1, 3)

    try:
        (output,) = _nax_kernel()(
            inputs=[
                queries,
                bank,
                pages,
                selected,
                mx.array([q_offset], dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
            ],
            template=[("GQA", _GQA), ("TOPK", _TOPK), ("PageRows", bank.shape[1])],
            grid=(length * 64, _KV_HEADS, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(1, length, _KV_HEADS * _GQA, _HEAD_DIM)],
            output_dtypes=[queries.dtype],
        )
        if _nax_ready is None:
            # MLX compiles the optional kernel on evaluation.
            mx.eval(output)
            logger.info(
                "Qwen4 sparse prefill is using Metal tensor units with paged KV"
            )
    except RuntimeError as exc:
        _nax_ready = False
        logger.warning("Qwen4 NAX QSA prefill unavailable: %s", exc)
        return None
    _nax_ready = True
    return output.transpose(0, 2, 1, 3)


@cache
def _verify_kernel(tree=False, local=False):
    return mx.fast.metal_kernel(
        name="qwen4_tree_nax_local"
        if local
        else "qwen4_tree_nax_verify"
        if tree
        else "qwen4_qsa_nax_verify",
        input_names=["q", "bank", "pages", "sel", "ends", "scale"]
        + (["ancestor"] if tree else [])
        + (["recent"] if local else []),
        output_names=["partials", "stats"],
        source=("#define LOCAL_TREE\n" if local else "")
        + ("#define TREE_PATH\n" if tree else "")
        + _GEOMETRY
        + "\n#define VERIFY_PAGES 1\n"
        + _VERIFY_INPUT
        + _ATTENTION
        + _VERIFY_OUTPUT
        + _STORE,
        header=_ATTN_HEADER,
        ensure_row_contiguous=False,
    )


_verify_ready: bool | None = None


def _verify_parts(cores: int, rows: int, kv_heads: int) -> int:
    """Target eight threadgroups per core, matching the decode occupancy target.

    Round up to a power of two so the 64 full KV tiles divide evenly.
    Keep at least two full tiles per partition and at most one SIMD
    group's worth of partials per output channel.
    """
    if cores <= 0:
        return 32
    groups = rows * kv_heads
    return min(32, 1 << ((8 * cores - 1) // groups).bit_length())


def try_qsa_nax_verify(
    q,
    bank,
    blocks,
    ends,
    tables,
    scale,
    *,
    ancestor=None,
    recent=None,
    partition_rows=None,
    gate=None,
    plan=None,
):
    """Split each independently selected 2K-key row across SIMD-group pairs."""
    global _verify_ready  # noqa: PLW0603
    if (
        _verify_ready is False
        or envs.VLLM_METAL_DISABLE_NAX
        or (_verify_ready is None and not get_ops().nax_supported())
    ):
        return None
    rows = partition_rows or len(ends)
    parts = (
        plan.qsa_parts
        if plan is not None and plan.rows == rows
        else _verify_parts(get_ops().detected_gpu_core_count(), rows, _KV_HEADS)
    )
    logger.info_once("Qwen4 NAX verify split: %d rows, %d parts", len(ends), parts)
    heads = len(ends) * _KV_HEADS * _GQA
    try:
        partials, stats = _verify_kernel(ancestor is not None, recent is not None)(
            inputs=[
                mx.contiguous(q).swapaxes(0, 2),
                bank,
                mx.contiguous(tables),
                mx.contiguous(blocks),
                ends if isinstance(ends, mx.array) else mx.array(ends, dtype=mx.int32),
                mx.array([scale], dtype=mx.float32),
            ]
            + ([ancestor] if ancestor is not None else [])
            + ([mx.contiguous(recent)] if recent is not None else []),
            template=[
                ("GQA", _GQA),
                ("TOPK", _TOPK),
                ("PARTS", parts),
                ("PageRows", bank.shape[1]),
            ],
            grid=(len(ends) * 64, _KV_HEADS, parts),
            threadgroup=(64, 1, 1),
            output_shapes=[(heads, parts, _HEAD_DIM), (heads, parts, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
        output = merge_paged_partials(q, partials, stats, gate)
        if _verify_ready is None:
            mx.eval(output)
    except (RuntimeError, ValueError) as exc:
        if _verify_ready:
            raise
        logger.warning("Qwen4 NAX verify unavailable: %s", exc)
        _verify_ready = False
        return None
    _verify_ready = True
    return output
