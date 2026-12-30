// SPDX-License-Identifier: Apache-2.0
// One thread reconciles an element of each query's sorted Top-K list.
// All lanes belong to one request. Both KV heads reuse the resulting list.
constexpr uint K = TopK;
const uint pair = threadgroup_position_in_grid.x;
const uint i = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint q0 = 2 * pair;
const uint q1 = min(q0 + 1, uint(sel_shape[1] - 1));
const uint end0 = params[0] + q0 + 1, end1 = params[0] + q1 + 1;
threadgroup int lists[2][K + 1];
threadgroup uint2 counts[K / 32];
threadgroup atomic_uint repeated;
lists[0][i] = clamp(sel[q0 * K + i], 0, int(end0 / 4) - 1);
lists[1][i] = clamp(sel[q1 * K + i], 0, int(end1 / 4) - 1);
if (i == 0) {
    lists[0][K] = lists[1][K] = INT_MAX;
    atomic_store_explicit(&repeated, 0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Insertion rank in the opposite row. A common block must count only once
// in the union, so subtract the number of earlier matches in this row.
const int2 key(lists[0][i], lists[1][i]);
if (i && (key.x <= lists[0][i - 1] || key.y <= lists[1][i - 1]))
    atomic_store_explicit(&repeated, 1, memory_order_relaxed);
uint2 rank = 0;
#pragma unroll
for (uint step = K; step; step >>= 1) {
    const uint2 p = min(rank + step, uint2(K));
    const int2 other(lists[1][p.x - 1], lists[0][p.y - 1]);
    rank = select(rank, p, other < key);
}
const uint2 match = uint2(int2(lists[1][rank.x], lists[0][rank.y]) == key);
uint2 before = simd_prefix_exclusive_sum(match);
if (thread_index_in_simdgroup == 31) counts[sg] = before + match;
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint j = 0; j < K / 32; ++j)
    if (j < sg) before += counts[j];

// Entries store a physical block index and two 3-bit visible lengths.
// Zero hides the entire block, 1..3 describe a causal tail, 4 a full block.
auto encode = [&](uint block, uint a, uint b) -> uint {
    constexpr uint per_page = PageRows / 4;
    const uint physical = pages[block / per_page] * per_page + block % per_page;
    return (physical << 6) | (b << 3) | a;
};
const size_t base = size_t(pair) * Capacity;
if (atomic_load_explicit(&repeated, memory_order_relaxed)) {
    // Preserve multiplicity if a fallback selector repeated a clamped ID.
    packed[base + i] = encode(key.x, 4, 0);
    packed[base + K + i] = encode(key.y, 0, 4);
    if (!i) sizes[pair] = 2 * K;
} else {
    packed[base + i + rank.x - before.x] = encode(key.x, 4, 4 * match.x);
    if (!match.y) packed[base + i + rank.y - before.y] = encode(key.y, 0, 4);
    if (i == K - 1) sizes[pair] = 2 * K - before.x - match.x;
}
threadgroup_barrier(mem_flags::mem_device);

// Consecutive queries can have only one open block between them. It
// may be complete for the second query and separately present above.
if (i < TileBlocks) {
    const uint a = end0 % 4, b = end1 % 4;
    const uint n = sizes[pair];
    packed[base + n + i] = (!i && (a || b))
        ? encode((a ? end0 : end1) / 4, a, b) : encode(0, 0, 0);
}
