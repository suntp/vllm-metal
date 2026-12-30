# SPDX-License-Identifier: Apache-2.0
"""Joint rejection for a sampled tree, including adaptively pruned siblings."""

from functools import lru_cache

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source
from vllm_metal.v1 import compact_nucleus as nuc

# A residual operation only changes atoms in the proposal support. Outside
# that set both the relative probabilities and the conditional draw stay
# unchanged through any number of siblings.
_ATOMS = """
        float outside = 0.f;
        float best = -INFINITY;
        uint winner = UINT_MAX;
        for (uint j = tid; j < n; j += 256) {
            uint i = sparse ? ids[j] : j;
            uint key = sparse ? cached_keys[j] : ordered_logit(scaled[base+i]);
            if (key < boundary || (key == boundary && i < token)) continue;
            bool listed = false;
            #pragma unroll
            for (uint h=0; h<16; ++h) listed |= i == uint(labels[r*16+h]);
            if (listed) continue;
            float w = sparse ? cached_weights[j] : weight_at(i);
            if (!(w > 0.f)) continue;
            outside += w;
            consider(scaled[base+i], seeds[r], positions[r], i, best, winner);
        }
        float other = block_mass(outside, sums, lane, simd);
        if (tid < 16) {
            uint i = labels[r*16+tid];
            uint key = ordered_logit(scaled[base+i]);
            atoms[r*17+tid] = (key > boundary || (key == boundary && i>=token)) ? weight_at(i) : 0.f;
        }
        threadgroup uint winners[8];
        float peak = simd_max(best);
        uint selected = simd_min(peak == best ? winner : UINT_MAX);
        if (!lane) { sums[simd] = peak; winners[simd] = selected; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd) {
            float score = lane < 8 ? sums[lane] : -INFINITY;
            float maximum_peak = simd_max(score);
            uint choice = simd_min(lane < 8 && score == maximum_peak ? winners[lane] : UINT_MAX);
            if (!lane) { atoms[r*17+16] = other; extra[r] = int(choice); }
        }
"""

_RESOLVE = """
        const uint lane = thread_index_in_simdgroup;
        const uint b = threadgroup_position_in_grid.x;
        const int begin = bounds[b], n = bounds[b+1]-begin;
        float enter[Width];
        int result[Width];
        for(int i=0; i<n; ++i){
            int r = begin+i;
            // A copy-only row is visited by matching a target draw, not
            // by accepting a probabilistic proposal. Start a new block.
            float a = parents[r] < 0 ? 1.f : enter[i];
            float p = lane<=16 ? atoms[r*17+lane] : 0.f;
            p /= simd_sum(p);
            int id = lane<16 ? labels[r*16+lane] : (lane==16 ? extra[r] : -1);
            float q = lane<16 ? probs[r*16+lane] : 0.f;
            for (int j=i+1; j<n; ++j) {
                if (parents[begin+j] != i) continue;
                int proposed = tokens[begin+j];
                float d = q / max(simd_sum(q), 1.e-37f);
                float w = a*p;
                float child = simd_max(id==proposed && d>0.f ? min(1.f,w/d) : 0.f);
                enter[j] = child;
                float delta = max(0.f,w-d);
                float z = simd_sum(delta);
                // After the child failed, the probability of continuing
                // is z/(1-a+z). Carry its residual law to the next sibling.
                if (z>0.f) p=delta/z;
                a = a>=1.f ? 1.f : (z/(1.f-a+z));
                if (id==proposed) q=0.f;
            }
            // Reserve counters [V,V+17) for the compact categorical,
            // V+17 for the independent continuation decision.
            float score = p>0.f ? log(p)-log(-log1p_neg(uniform32(seeds[r],positions[r],V+lane))) : -INFINITY;
            float top = simd_max(score);
            int fallback = simd_min(score==top ? id : INT_MAX);
            result[i] = (a>=1.f || uniform32(seeds[r],positions[r],V+17)<a) ? fallback : -1;
        }
        // Resolve deepest rows first. The first successful sibling wins.
        for(int i=n-1; i>0; --i){
            int parent=parents[begin+i];
            if(parent>=0 && result[i]>=0)result[parent]=tokens[begin+i];
        }
        if(lane<uint(n))draws[begin+lane]=max(0,result[lane]);
"""


@lru_cache(maxsize=1)
def kernels():
    header = _read_v2_metal_source("sampling.metal") + "\n" + nuc._HEADER
    return (
        mx.fast.metal_kernel(
            name="tree_block_atoms",
            input_names=[
                "scaled",
                "rank_cut",
                "limits",
                "seeds",
                "positions",
                "candidates",
                "labels",
            ],
            output_names=["cut", "last", "atoms", "extra"],
            header=header,
            source=nuc._ROWS + nuc._RANKED + nuc._SELECT + _ATOMS,
        ),
        mx.fast.metal_kernel(
            name="tree_block_paths",
            input_names=[
                "atoms",
                "extra",
                "seeds",
                "positions",
                "labels",
                "probs",
                "tokens",
                "parents",
                "bounds",
            ],
            output_names=["draws"],
            header=header,
            source=_RESOLVE,
        ),
    )


def sample(scaled, limits, seeds, tree, ranks, bounds, width, *, local=False):
    rows, vocab = scaled.shape
    labels, q, tokens, parents, starts, _ = tree
    positions = mx.arange(rows, dtype=mx.int32)
    if local:
        positions = positions - starts
    weights, candidates = nuc._ranked_candidates(scaled, ranks)
    compact, _ = kernels()
    cut, last, atoms, extra = compact(
        inputs=[
            scaled,
            weights,
            mx.array(limits, mx.float32),
            seeds,
            positions,
            candidates,
            labels,
        ],
        template=[("V", vocab), ("CAP", nuc._CAPACITY)],
        grid=(256 * rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 1), (rows, 1), (rows, 17), (rows,)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.int32],
    )
    return (
        cut,
        last,
        resolve(
            atoms,
            extra,
            seeds,
            labels,
            q,
            tokens,
            parents,
            bounds,
            vocab,
            width,
            positions,
        ),
    )


def resolve(
    atoms,
    extra,
    seeds,
    labels,
    q,
    tokens,
    parents,
    bounds,
    vocab,
    width,
    positions=None,
):
    """Resolve compact target probabilities without the vocabulary projection."""
    _, verify = kernels()
    rows = tokens.size
    if positions is None:
        positions = mx.arange(rows, dtype=mx.int32)
    return verify(
        inputs=[atoms, extra, seeds, positions, labels, q, tokens, parents, bounds],
        template=[("V", vocab), ("Width", width)],
        grid=(32 * (bounds.size - 1), 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.int32],
    )[0]
