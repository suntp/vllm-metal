# SPDX-License-Identifier: Apache-2.0
"""Select a top-p boundary per row, including overflow, entirely on Metal."""

from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

import mlx.core as mx

_CAPACITY = 1024
_ORDER = """
        // Unsigned order on logits. Treat signed zeros as a single tie.
        inline uint ordered_logit(float x) {
            uint u = as_type<uint>(x == 0.f ? 0.f : x);
            return u ^ ((u >> 31) ? ~0u : 0x80000000u);
        }
"""
_HEADER = (
    _ORDER
    + """
        inline void consider(float value, long seed, int pos, uint i,
                             thread float& best, thread uint& winner) {
            value -= log(-log1p_neg(uniform32(seed, pos, i)));
            if (value > best || (value == best && i < winner)) {
                best = value;
                winner = i;
            }
        }
        inline float block_mass(float value, threadgroup float* sums,
                                uint lane, uint simd) {
            float part = simd_sum(value);
            if (lane == 0) sums[simd] = part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = simd_sum(lane < 8 ? sums[lane] : 0.f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return total;
        }
"""
)
_DRAW = """
        // Reuse the same native token-keyed noise as the dense sampler.
        float best = -INFINITY;
        uint winner = UINT_MAX;
        for (uint j = tid; j < n; j += 256) {
            uint i = sparse ? ids[j] : j;
            float value = scaled[base+i];
            uint key = ordered_logit(value);
            if (key < boundary || (key == boundary && i < token)) continue;
"""
_CORRECTION = """
            if (!position) {
                float residual = prob[base+i] - retained * proposal[(r/2)*V+i];
                if (residual <= 0.f) continue;
                value = log(residual);
            }
"""
_REDUCE = """
            consider(value, seeds[r], position, i, best, winner);
        }
        threadgroup uint winners[8];
        float peak = simd_max(best);
        uint selected = simd_min(peak == best ? winner : UINT_MAX);
        if (!lane) { sums[simd] = peak; winners[simd] = selected; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd) {
            float score = lane < 8 ? sums[lane] : -INFINITY;
            uint index = lane < 8 ? winners[lane] : UINT_MAX;
            float maximum = simd_max(score);
            uint id = simd_min(score == maximum ? index : UINT_MAX);
            // If FP32 subtraction erased all residual mass, recover
            // from the retained target support with the same Gumbels.
            if (id == UINT_MAX) {
                float peak2 = -INFINITY;
                uint winner2 = UINT_MAX;
                for (uint j = lane; j < n; j += 32) {
                    uint i = sparse ? ids[j] : j;
                    float raw = scaled[base+i];
                    uint key = ordered_logit(raw);
                    if (key < boundary || (key == boundary && i < token)) continue;
                    consider(raw, seeds[r], position, i, peak2, winner2);
                }
                float recovered = simd_max(peak2);
                id = simd_min(peak2 == recovered ? winner2 : UINT_MAX);
            }
            if (!lane) draws[r] = int(id == UINT_MAX ? 0 : id);
        }
"""
_SELECT = """
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint out = threadgroup_position_in_grid.x;
        const uint r = out;
        const uint base = r * V;
        const float p = limits[r];
        threadgroup float sums[8];
        const uint offset = r * (CAP+1);
        const device uint *ids = candidates + offset + 1;
        uint n = candidates[offset];
        threadgroup uint certain;
        threadgroup uint cached_keys[CAP];
        threadgroup float cached_weights[CAP];
        if (!tid) certain = UINT_MAX;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mass = 0.f;
        if (n <= CAP) {
            for (uint j = tid; j < n; j += 256) {
                uint i = ids[j];
                float w = prob[base + i];
                mass += w;
                cached_keys[j] = ordered_logit(scaled[base+i]);
                cached_weights[j] = w;
                if (w > max(p, .5f) + 1.e-5f) certain = i;
            }
        }
        float covered = block_mass(mass, sums, lane, simd);
        if (certain != UINT_MAX) {
            if (tid == 0) {
                cut[out] = scaled[base + certain];
                last[out] = certain;
                draws[out] = int(certain);
            }
            return;
        }
        const bool sparse = n <= CAP && covered > p + 1.e-5f;
        if (!sparse) n = V;

        // The largest key with at least p mass at or above it is the
        // inclusive nucleus boundary. Resolve equal logits in descending
        // token order, as in argsort(...)[..., ::-1].
        uint boundary = 0, token = 0;
        for (int bit = 31; bit >= 0; --bit) {
            uint candidate = boundary | (1u << bit);
            float above = 0.f;
            for (uint j = tid; j < n; j += 256) {
                uint key = sparse ? cached_keys[j] : ordered_logit(scaled[base+j]);
                if (key >= candidate)
                    above += sparse ? cached_weights[j] : prob[base+j];
            }
            if (block_mass(above, sums, lane, simd) >= p) boundary = candidate;
        }

        // Resolve equal keys without allocating a dense mask.
        for (uint bit = 1u << (31 - clz(uint(V))); bit; bit >>= 1) {
            uint candidate = token | bit;
            float above = 0.f;
            for (uint j = tid; j < n; j += 256) {
                uint i = sparse ? ids[j] : j;
                uint key = sparse ? cached_keys[j] : ordered_logit(scaled[base+i]);
                if (key > boundary || (key == boundary && i >= candidate))
                    above += sparse ? cached_weights[j] : prob[base+i];
            }
            if (block_mass(above, sums, lane, simd) >= p) token = candidate;
        }
        if (tid == 0) {
            cut[out] = as_type<float>(boundary ^ ((boundary >> 31) ? 0x80000000u : ~0u));
            last[out] = token;
        }

"""
_POSITION = """
        int position = positions[r];
        if (position < 0) {
            // A bonus only needs to retain the number of candidates.
            if (!tid) draws[r] = -int(n) - 1;
            return;
        }
"""
# The even row verifies the draft. The odd row independently draws the
# bonus. Multiplying q by the retained mass avoids normalizing a dense p.
_VERIFY = """
        int position = int(r & 1);
        float retained = 0.f;
        if (!position) {
            float kept = 0.f;
            for (uint j = tid; j < n; j += 256) {
                uint i = sparse ? ids[j] : j;
                uint key = sparse ? cached_keys[j] : ordered_logit(scaled[base+i]);
                if (key > boundary || (key == boundary && i >= token))
                    kept += sparse ? cached_weights[j] : prob[base+i];
            }
            retained = block_mass(kept, sums, lane, simd);
            uint d = drafts[r/2];
            uint key = ordered_logit(scaled[base+d]);
            if (key > boundary || (key == boundary && d >= token)) {
                float q = proposal[(r/2)*V+d];
                // V is outside the token range used by the correction draw.
                float u = uniform32(seeds[r], position, V);
                float pd = prob[base+d];
                if (pd >= retained * q || u * (retained * q) < pd) {
                    if (!tid) draws[r] = int(d);
                    return;
                }
            }
        }
"""
_BONUS = """
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint request = threadgroup_position_in_grid.x;
        const uint r = request * 2 + 1;
        const uint base = r * V;
        if (!tid) draws[r-1] = first[r-1];
        if (first[r] >= 0 || first[r-1] != drafts[request]) {
            if (!tid) draws[r] = max(0, first[r]);
            return;
        }
        threadgroup float sums[8];
        uint prior = 0;
        for (uint i = tid; i < request; i += 256)
            prior += uint(first[2*i] == drafts[i]);
        int position = int(block_mass(float(prior), sums, lane, simd));
        uint n = uint(-first[r] - 1);
        bool sparse = n <= CAP;
        const device uint *ids = candidates + r * (CAP+1) + 1;
        uint token = last[r];
        uint boundary = ordered_logit(cut[r]);
"""


@lru_cache(maxsize=1)
def _kth_kernel():
    return mx.fast.metal_kernel(
        name="mtp_kth_threshold",
        input_names=["scaled", "candidates", "ranks"],
        output_names=["threshold"],
        header=_ORDER,
        source="""
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint simd = simdgroup_index_in_threadgroup;
        const device uint* c = candidates + r * (CAP + 1);
        const device float* row = scaled + ulong(r) * V;
        uint n = c[0], k = ranks[r];
        bool small = n <= CAP && n >= k;
        threadgroup uint keys[CAP];
        threadgroup uint counts[8];
        if (small) {
            for (uint j = tid; j < n; j += 256)
                keys[j] = ordered_logit(row[c[j+1]]);
        } else n = V;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cut = 0;
        for (int bit = 31; bit >= 0; --bit) {
            uint trial = cut | (1u << bit);
            uint count = 0;
            for (uint j = tid; j < n; j += 256) {
                uint key = small ? keys[j] : ordered_logit(row[j]);
                count += uint(key >= trial);
            }
            uint partial = simd_sum(count);
            if (!lane) counts[simd] = partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_sum(lane < 8 ? counts[lane] : 0u) >= k) cut = trial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!tid)
            threshold[r] = as_type<float>(cut ^ ((cut >> 31) ? 0x80000000u : ~0u));
        """,
    )


def supports_compact_topk(vocab: int, k: int) -> bool:
    # A larger rank cannot fit even before including ties. Leave it to
    # the ordinary sampler instead of always taking the dense radix pass.
    return 0 < k < vocab and k <= _CAPACITY


def topk_mask(scaled: mx.array, ranks: list[int]) -> mx.array:
    """Keep every logit at the kth value, including ties beyond the rank."""
    rows, vocab = scaled.shape
    # Each tile maximum represents a different token. Their kth largest
    # value is a lower bound even if a trailing partial tile is omitted.
    # The compact pass still scans all tokens. Overflow selects on the full row.
    width = min(256, vocab // max(ranks))
    tiles = vocab // width
    x = scaled[:, : tiles * width].reshape(rows, tiles, width)
    k = mx.array(ranks, mx.uint32)
    maxima = mx.sort(mx.max(x, axis=-1), axis=-1)
    floor = mx.take_along_axis(maxima, (tiles - k)[:, None], axis=-1)
    candidates = _collect(scaled, floor)
    (cut,) = _kth_kernel()(
        inputs=[scaled, candidates, k],
        template=[("V", vocab), ("CAP", _CAPACITY)],
        grid=(256 * rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 1)],
        output_dtypes=[mx.float32],
    )
    return mx.where(scaled < cut, -mx.inf, scaled)


@lru_cache(maxsize=1)
def _compact():
    return mx.fast.metal_kernel(
        name="mtp_nucleus_compact",
        input_names=["values", "floor_value"],
        output_names=["candidates"],
        atomic_outputs=True,
        source="""
        uint index = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        if (values[r * V + index] >= floor_value[r]) {
            uint start = r * (CAP + 1);
            uint j = atomic_fetch_add_explicit(candidates + start, 1u, memory_order_relaxed);
            if (j < CAP)
                atomic_store_explicit(candidates + start + 1 + j, index, memory_order_relaxed);
        }
        """,
    )


def _collect(values: mx.array, floor: mx.array) -> mx.array:
    rows, vocab = values.shape
    (candidates,) = _compact()(
        inputs=[values, floor],
        template=[("V", vocab), ("CAP", _CAPACITY)],
        grid=(vocab, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, _CAPACITY + 1)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )
    return candidates


@lru_cache(maxsize=3)
def _kernel(name: Literal["select", "bonus", "verify"]):
    from vllm_metal.metal import _read_v2_metal_source

    if name == "bonus":
        inputs = ["scaled", "seeds", "first", "drafts", "cut", "last", "candidates"]
        source = _BONUS + _DRAW
    else:
        verify = name == "verify"
        inputs = ["scaled", "prob", "limits", "seeds", "candidates"]
        inputs += ["drafts", "proposal"] if verify else ["positions"]
        source = _SELECT + (_VERIFY if verify else _POSITION) + _DRAW
        if verify:
            source += _CORRECTION
    return mx.fast.metal_kernel(
        name="mtp_nucleus_" + name,
        input_names=inputs,
        output_names=["draws"] if name == "bonus" else ["cut", "last", "draws"],
        header=_read_v2_metal_source("sampling.metal") + "\n" + _HEADER,
        source=source + _REDUCE,
    )


def draw_nucleus(
    scaled: mx.array,
    top_p: list[float],
    seeds: mx.array,
    positions: mx.array | None = None,
    bonus_drafts: Sequence[int] | None = None,
    *,
    verification: tuple[mx.array, mx.array] | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return inclusive cutoffs, tie IDs and samples for pre-scaled rows.

    For rejection sampling, pass (scheduled IDs, proposal probabilities).
    Even rows verify drafts and odd rows draw bonuses.
    A negative lane defers that bonus until its compacted rank is known.
    A negative first-pass output encodes -(candidate count + 1).
    """
    rows, vocab = scaled.shape
    if verification is not None:
        drafts, proposal = verification
        if (
            positions is not None
            or bonus_drafts is not None
            or rows % 2
            or drafts.shape != (rows // 2,)
            or proposal.shape != (rows // 2, vocab)
        ):
            raise ValueError("Expected a proposal per pair of target rows")
        extra = [drafts, proposal]
    else:
        if positions is None:
            raise ValueError("Missing sampling positions")
        extra = [positions]
    template = [("V", vocab), ("CAP", _CAPACITY)]
    prob = mx.softmax(scaled, axis=-1)
    candidates = _collect(prob, mx.full((rows,), 1.0 / (16 * _CAPACITY), mx.float32))
    cut, last, draws = _kernel("verify" if verification is not None else "select")(
        inputs=[
            scaled,
            prob,
            mx.array(top_p, mx.float32),
            seeds,
            candidates,
            *extra,
        ],
        template=template,
        grid=(256 * rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (rows, 1),
            (rows, 1),
            (rows,),
        ],
        output_dtypes=[mx.float32, mx.uint32, mx.int32],
    )
    if bonus_drafts is not None:
        (draws,) = _kernel("bonus")(
            inputs=[
                scaled,
                seeds,
                draws,
                mx.array(bonus_drafts, mx.int32),
                cut,
                last,
                candidates,
            ],
            template=template,
            grid=(256 * (rows // 2), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows,)],
            output_dtypes=[mx.int32],
        )
    return cut, last, draws


def compact_nucleus(scaled: mx.array, top_p: list[float]) -> mx.array:
    rows, vocab = scaled.shape
    cut, last, _ = draw_nucleus(
        scaled, top_p, mx.zeros((rows,), mx.int64), mx.full((rows,), -1, mx.int32)
    )
    keep = (scaled > cut) | (
        (scaled == cut) & (mx.arange(vocab, dtype=mx.uint32) >= last)
    )
    return mx.where(keep, scaled, -mx.inf)
