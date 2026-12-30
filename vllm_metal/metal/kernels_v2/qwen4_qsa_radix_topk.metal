// SPDX-License-Identifier: Apache-2.0
// Select the stable top 512 by value, then emit their chronological indices.
constexpr uint BINS = 8;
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
// A path can close several index blocks. Read the compact new scores
// in place without copying the committed prefix into a second matrix.
#ifdef TREE_KEY
const uint first_new=uint(columns[row]);
#define QSA_SCORE(i) (uint(i)-first_new<uint(TREE_KEY) ? extra[row*TREE_KEY+uint(i)-first_new] : row_scores[i])
#else
#define QSA_SCORE(i) row_scores[i]
#endif
device int* row_indices = selected + size_t(row) * TOPK;
if (valid <= TOPK) {
    for (uint i = tid; i < TOPK; i += THREADS) {
        row_indices[i] = i < TOPK - valid ? -1 : int(i - (TOPK - valid));
    }
    return;
}

threadgroup atomic_uint histogram[BINS][RADIX];
threadgroup uint group_totals[GROUPS];
threadgroup uint selected_digit, selected_rank, selected_count;
// Short rows use the ordinary byte-wise scan. The shortlist holds keys,
// never positions: the last pass below still resolves ties in index order.
constexpr uint CAPACITY = MASK_WORDS > 1 ? 4 * TOPK : 1;
threadgroup uint candidates[CAPACITY];
threadgroup atomic_uint stored;

auto exclusive_sum = [&](uint count) -> uint {
    const uint position = simd_prefix_exclusive_sum(count);
    if (lane == 31) group_totals[group] = position + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint earlier = 0;
    for (uint i = 0; i < group; ++i) earlier += group_totals[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return earlier + position;
};

auto clear_histogram = [&]() {
    for (uint i = tid; i < BINS * RADIX; i += THREADS)
        atomic_store_explicit(&histogram[i / RADIX][i % RADIX], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
};

auto select_digit = [&](uint rank) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bin = 255 - tid % 256;
    uint count = 0;
    if (tid < RADIX) {
        for (uint i = 0; i < BINS; ++i)
            count += atomic_load_explicit(&histogram[i][bin], memory_order_relaxed);
    }
    const uint larger = exclusive_sum(count);
    if (larger < rank && rank <= larger + count) {
        selected_digit = bin;
        selected_rank = rank - larger;
        selected_count = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
};

uint prefix = 0;
uint filter = 0;
uint rank = TOPK;
int shift = 24;
bool compact = false;
// If all entries in the boundary bin are required, its lower bound
// already separates the winners. No remaining key bytes can change them.
bool whole_bin = false;
uint size = valid;
if constexpr (MASK_WORDS > 1) {
    // Coarse order-preserving bins span the common range around 1.0.
    // The two saturated bins restart from the full FP32 key.
    constexpr int origin = int(0xbf800000u >> 20) - 128;
    if (tid == 0) atomic_store_explicit(&stored, 0, memory_order_relaxed);
    clear_histogram();
    for (uint i = tid; i < valid; i += THREADS) {
        uint key = qsa_score_key(QSA_SCORE(i));
        uint bin = uint(clamp(int(key >> 20) - origin, 0, 255));
        atomic_fetch_add_explicit(&histogram[group % BINS][bin], 1, memory_order_relaxed);
    }
    select_digit(rank);
    if (selected_digit != 0 && selected_digit != 255) {
        prefix = (selected_digit + origin) << 20;
        filter = 0xfff00000u;
        rank = selected_rank;
        whole_bin = rank == selected_count;
        shift = whole_bin ? -1 : 16;
        compact = selected_count <= CAPACITY;
        size = compact ? selected_count : valid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (; shift >= 0; shift -= 8) {
    clear_histogram();
    // Collect the threshold bin during the first refinement scan. If it
    // overflows, continue filtering the original row without dropping ties.
    const bool collect = compact && shift == 16;
    const bool cached = compact && !collect;
    const uint end = cached ? size : valid;
    for (uint i = tid; i < end; i += THREADS) {
        const uint key = cached ? candidates[i] : qsa_score_key(QSA_SCORE(i));
        if ((key & filter) != prefix) continue;
        if (collect) {
            const uint at = atomic_fetch_add_explicit(&stored, 1, memory_order_relaxed);
            candidates[at] = key;
        }
        atomic_fetch_add_explicit(
            &histogram[group % BINS][(key >> shift) & 255u], 1, memory_order_relaxed
        );
    }
    select_digit(rank);
    prefix |= selected_digit << shift;
    filter |= 255u << shift;
    rank = selected_rank;
    whole_bin = rank == selected_count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (whole_bin) break;
}

// Compact in index order. MLX's increasing stable sort keeps the last
// indices at the threshold when the top-K slice intersects a tie.
const uint per_thread = (valid + THREADS - 1) / THREADS;
const uint start = tid * per_thread;
const uint length = start < valid ? min(per_thread, valid - start) : 0;
uint keep_masks[MASK_WORDS];
uint equal_masks[MASK_WORDS];
uint equals = 0;
for (uint word = 0; word < MASK_WORDS; ++word) {
    const uint base = word * 32;
    uint larger = 0;
    uint equal = 0;
    for (uint bit = 0; bit < 32 && base + bit < length; ++bit) {
        const uint key = qsa_score_key(QSA_SCORE(start + base + bit));
        if (key > prefix) larger |= 1u << bit;
        if (key == prefix) equal |= 1u << bit;
    }
    keep_masks[word] = larger;
    equal_masks[word] = equal;
    equals += popcount(equal);
}
const uint earlier_equals = exclusive_sum(equals);
uint equal_total = 0;
for (uint i = 0; i < GROUPS; ++i) equal_total += group_totals[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
// prefix is a lower bound when refinement stopped early. Keep
// entries exactly at that bound as well as every larger key.
const uint skip = whole_bin ? 0u : equal_total - rank;
// Drop the earliest tied indices across all words of this thread's slice.
uint remove = skip > earlier_equals ? min(skip - earlier_equals, equals) : 0;
uint count = 0;
for (uint word = 0; word < MASK_WORDS; ++word) {
    uint equal = equal_masks[word];
    while (remove && equal) {
        equal &= equal - 1;
        --remove;
    }
    keep_masks[word] |= equal;
    count += popcount(keep_masks[word]);
}
uint pos = exclusive_sum(count);
for (uint word = 0; word < MASK_WORDS; ++word) {
    uint keep = keep_masks[word];
    while (keep) {
        row_indices[pos++] = int(start + word * 32 + ctz(keep));
        keep &= keep - 1;
    }
}

#undef QSA_SCORE
