// SPDX-License-Identifier: Apache-2.0
// One threadgroup owns the route histogram and the shared projection grid.
// Indices come directly from the router's top-k over EXPERTS columns.
threadgroup atomic_uint cursors[EXPERTS];
threadgroup uint subtotals[32];
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint count = params[0];
const uint stride = threads_per_threadgroup.x;
if (tid < EXPERTS) atomic_store_explicit(&cursors[tid], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = tid; r < count; r += stride) {
    atomic_fetch_add_explicit(&cursors[indices[r]], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

auto prefix = [&](uint value) {
    uint start = simd_prefix_exclusive_sum(value);
    const uint sum = simd_sum(value);
    if (thread_index_in_simdgroup == 0) subtotals[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) start += subtotals[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return start;
};
const uint height = tid < EXPERTS
    ? atomic_load_explicit(&cursors[tid], memory_order_relaxed) : 0;
const uint begin = prefix(height);
if (tid < EXPERTS) atomic_store_explicit(&cursors[tid], begin, memory_order_relaxed);
auto emit = [&](device uint* tiles, device uint* live, uint size) {
    const uint n = (height + size - 1) / size;
    const uint offset = prefix(n);
    if (tid == EXPERTS - 1) live[0] = offset + n;
    for (uint i = 0; i < n; ++i) {
        const uint delta = i * size;
        ((device uint4*)tiles)[offset + i] =
            uint4(begin + delta, tid, min(height - delta, size), 0);
    }
};
emit(tiles, count_out, SEGMENT_ROWS);

// Each projection is row independent. Preserve the original top-k order
// for the BF16 sum even when two rows of one expert exchange positions.
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = tid; r < count; r += stride) {
    const uint dest = atomic_fetch_add_explicit(&cursors[indices[r]], 1u, memory_order_relaxed);
    rows[dest] = r / TOP_K;
    inverse[r] = dest;
}
