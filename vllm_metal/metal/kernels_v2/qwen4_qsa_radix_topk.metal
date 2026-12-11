// SPDX-License-Identifier: Apache-2.0
// Select the stable top 512 by value, then emit their chronological indices.
constexpr uint THREADS = 256;
constexpr uint GROUPS = THREADS / 32;
constexpr uint RADIX = 256;
constexpr uint TOPK = 512;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
const uint width = scores_shape[1];
const uint valid = uint(clamp(visible[row], 0, int(width)));
const device float* row_scores = scores + size_t(row) * width;
device int* row_indices = selected + size_t(row) * TOPK;
if (valid <= TOPK) {
    for (uint i = tid; i < TOPK; i += THREADS) {
        row_indices[i] = i < TOPK - valid ? -1 : int(i - (TOPK - valid));
    }
    return;
}

threadgroup atomic_uint histogram[GROUPS][RADIX];
threadgroup uint group_totals[GROUPS];
threadgroup uint selected_digit, selected_rank;

auto exclusive_sum = [&](uint count) -> uint {
    const uint position = simd_prefix_exclusive_sum(count);
    if (lane == 31) group_totals[group] = position + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint earlier = 0;
    for (uint i = 0; i < group; ++i) earlier += group_totals[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return earlier + position;
};

uint prefix = 0;
uint filter = 0;
uint rank = TOPK;
for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = 0; i < GROUPS; ++i) {
        atomic_store_explicit(&histogram[i][tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < valid; i += THREADS) {
        const uint key = qsa_score_key(row_scores[i]);
        if ((key & filter) == prefix) {
            atomic_fetch_add_explicit(
                &histogram[group][(key >> shift) & 255u], 1, memory_order_relaxed
            );
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bin = 255 - tid;
    uint count = 0;
    for (uint i = 0; i < GROUPS; ++i) {
        count += atomic_load_explicit(&histogram[i][bin], memory_order_relaxed);
    }
    const uint larger = exclusive_sum(count);
    if (larger < rank && rank <= larger + count) {
        selected_digit = bin;
        selected_rank = rank - larger;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= selected_digit << shift;
    filter |= 255u << shift;
    rank = selected_rank;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Compact in index order. MLX's increasing stable sort keeps the last
// indices at the threshold when the top-K slice intersects a tie.
const uint per_thread = (valid + THREADS - 1) / THREADS;
const uint start = tid * per_thread;
uint larger_mask = 0;
uint equal_mask = 0;
for (uint item = 0; item < per_thread && start + item < valid; ++item) {
    const uint key = qsa_score_key(row_scores[start + item]);
    const uint bit = 1u << item;
    if (key > prefix) larger_mask |= bit;
    if (key == prefix) equal_mask |= bit;
}
const uint equals = popcount(equal_mask);
const uint earlier_equals = exclusive_sum(equals);
uint equal_total = 0;
for (uint i = 0; i < GROUPS; ++i) equal_total += group_totals[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint skip = equal_total - rank;
const uint remove = skip > earlier_equals ? min(skip - earlier_equals, equals) : 0;
for (uint i = 0; i < remove; ++i) equal_mask &= equal_mask - 1;
uint keep = larger_mask | equal_mask;
uint pos = exclusive_sum(popcount(keep));
while (keep) {
    row_indices[pos++] = int(start + ctz(keep));
    keep &= keep - 1;
}
