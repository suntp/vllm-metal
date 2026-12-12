// SPDX-License-Identifier: Apache-2.0
// Expert runs and tile ordering adapted from oMLX m5_gather_qmm_nax.
constexpr uint TILE_ROWS = BM;
threadgroup uint bounds_start[MAX_EXPERTS];
threadgroup uint bounds_end[MAX_EXPERTS];
threadgroup uint group_counts[32];

const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint thread_idx = thread_index_in_threadgroup;
const uint num_threads = threads_per_threadgroup.x;
const uint num_groups = num_threads / 32;
const uint route_count = uint(params[0]);
const uint experts = uint(params[1]);
const uint capacity = uint(params[2]);

if (thread_idx < experts) {
    bounds_start[thread_idx] = bounds_end[thread_idx] = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint base = 4 * thread_idx; base < route_count; base += 4 * num_threads) {
    const uint count = min(4u, route_count - base);
    uint window[6];
    window[0] = base > 0 ? expert_ids[base - 1] : UINT_MAX;
    for (uint j = 0; j < 4; ++j) {
        window[j + 1] = j < count ? expert_ids[base + j] : UINT_MAX;
    }
    window[5] = base + 4 < route_count ? expert_ids[base + 4] : UINT_MAX;
    for (uint j = 0; j < count; ++j) {
        const uint expert = window[j + 1];
        if (expert >= experts) continue;
        if (window[j] != expert) bounds_start[expert] = base + j;
        if (window[j + 2] != expert) bounds_end[expert] = base + j + 1;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint begin = thread_idx < experts ? bounds_start[thread_idx] : 0;
const uint end = thread_idx < experts ? bounds_end[thread_idx] : 0;
const uint count = (end - begin + TILE_ROWS - 1) / TILE_ROWS;
const uint offset_in_group = simd_prefix_exclusive_sum(count);
const uint group_count = simd_sum(count);
if (lane == 0) group_counts[group] = group_count;
threadgroup_barrier(mem_flags::mem_threadgroup);

uint start = offset_in_group;
uint total = 0;
for (uint g = 0; g < num_groups; ++g) {
    if (g < group) start += group_counts[g];
    total += group_counts[g];
}
for (uint tile = 0; tile < count && start + tile < capacity; ++tile) {
    const uint row = begin + tile * TILE_ROWS;
    ((device uint4*)tiles)[start + tile] =
        uint4(row, thread_idx, min(TILE_ROWS, end - row), 0);
}
if (thread_idx == 0) tile_count[0] = min(total, capacity);
