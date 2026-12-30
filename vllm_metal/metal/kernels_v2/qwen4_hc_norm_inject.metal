// SPDX-License-Identifier: Apache-2.0

// Fuse grouped RMSNorm and affine8 injection for Qwen4-35B.
#ifdef HC_DECODE_DOWN
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
#endif
constexpr uint HIDDEN = 2048;
constexpr uint STREAMS = 4;
constexpr uint WIDTH = STREAMS * HIDDEN;
constexpr uint SIMD_GROUPS = 16;

const uint token = threadgroup_position_in_grid.z;
#ifdef HC_DECODE_DOWN
const uint tile = threadgroup_position_in_grid.x;
#else
constexpr uint tile = 0;
#endif
const uint thread_id = thread_index_in_threadgroup;
const uint simd_group = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t base = size_t(token) * WIDTH;
const uint col = thread_id * 4;

threadgroup float partials[STREAMS][SIMD_GROUPS];
threadgroup vec<T, 4> normalized[WIDTH / 4];
float4 values[STREAMS];
#ifndef HC_NO_WRITE
#ifdef HC_MERGE_EXPERTS
const uint offset = token * 8;
vec<T,4> partial(0);
#pragma clang loop unroll(full)
for (uint r = 0; r < 8; ++r) {
    const uint slot = inverse[offset+r];
    const auto vecx = *reinterpret_cast<const device vec<T,4>*>(ordered+slot * HIDDEN + col);
    const vec<T,4> product=vec<T,4>(float4(vecx)*float(scores[offset+r]));
    partial=vec<T,4>(float4(partial)+float4(product));
}
const auto shared_x = *reinterpret_cast<const device vec<T,4>*>(branch + size_t(token) * HIDDEN + col);
const vec<T,4> product=vec<T,4>(float4(shared_x)*float(coeff[token]));
const float4 addend = float4(vec<T,4>(float4(partial)+float4(product)));
#else
const device T* branch_row = branch + size_t(token) * HIDDEN + col;
const float4 addend = float4(*reinterpret_cast<const device vec<T, 4>*>(branch_row));
#endif
#endif

// Match MLX's row reduction: four consecutive squares per thread,
// then simd_sum within and across the 16 SIMD groups.
for (uint stream = 0; stream < STREAMS; ++stream) {
    const size_t address = base + stream * HIDDEN + col;
    const auto x = *reinterpret_cast<const device vec<T, 4>*>(residual + address);
#ifdef HC_NO_WRITE
    const auto y = x;
#else
    const float coefficient = float(previous_gate[size_t(token) * STREAMS + stream]);
    // The multiply rounds to the model dtype before the residual addition.
    const vec<T, 4> y = vec<T, 4>(float4(x) + float4(vec<T, 4>(addend * coefficient)));
    if (tile == 0) *reinterpret_cast<device vec<T, 4>*>(written + address) = y;
#endif
    const float4 v = float4(y);
    values[stream] = v;
    const float4 squares = v * v;
    const float total = ((squares.x + squares.y) + squares.z) + squares.w;
    const float partial = simd_sum(total);
    if (lane == 0) partials[stream][simd_group] = partial;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint stream = 0; stream < STREAMS; ++stream) {
    const float total = simd_sum(
        lane < SIMD_GROUPS ? partials[stream][lane] : 0.0f);
    const float inv = metal::precise::rsqrt(total * (1.0f / 2048.0f) + eps[0]);
    const device T* w = norm_weight + stream * HIDDEN + col;
    const float4 weight = float4(float(w[0]), float(w[1]), float(w[2]), float(w[3]));
    const vec<T, 4> value = vec<T, 4>((values[stream] * inv) * (1.0f + weight));
    const uint offset = stream * (HIDDEN / 4) + thread_id;
    normalized[offset] = value;
    // The Metal kernel allocates normed as a contiguous output.
    if (tile == 0) reinterpret_cast<device vec<T, 4>*>(normed + base)[offset] = value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const threadgroup T* input = reinterpret_cast<const threadgroup T*>(normalized);
#ifdef HC_DECODE_DOWN
// Recompute the four local reductions per tile. No cross-threadgroup
// synchronization or reads of another tile's device outputs are needed.
const uint row = tile * SIMD_GROUPS + simd_group;
if (row < RANK) {
    T down[1];
    hc_qmv<WIDTH, false>(input, down_w, down_s, down_b, row, lane, down);
    if (lane == 0) {
        const T arg = down[0] / T(STREAMS);
        low[row] = arg * hc_sigmoid(arg);
    }
    return;
}
#endif

#ifndef HC_FINAL
// The extra tile has one SIMD group per gate with the same eight-value
// fold as the singleton QMV. Only gathered windows use four values per lane.
#ifdef HC_DECODE_DOWN
constexpr uint ROWS = 1;
#else
constexpr uint ROWS = GATHER_INJECT ? 1 : STREAMS;
#endif
const uint first_row = simd_group * ROWS;
if (first_row >= STREAMS) return;
T projected[ROWS];
hc_qmv<WIDTH, GATHER_INJECT>(input, weights, scales, biases, first_row, lane, projected);
if (lane == 0) {
    for (uint r = 0; r < ROWS; ++r) {
        const T arg = projected[r] / T(STREAMS);
        injection[token * STREAMS + first_row + r] = T(2) * hc_sigmoid(arg);
    }
}
#endif
