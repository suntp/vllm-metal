// SPDX-License-Identifier: Apache-2.0

// Fuse grouped RMSNorm and affine8 injection for Qwen4-35B.
constexpr uint HIDDEN = 2048;
constexpr uint STREAMS = 4;
constexpr uint WIDTH = STREAMS * HIDDEN;
constexpr uint SIMD_GROUPS = 16;

const uint token = threadgroup_position_in_grid.z;
const uint thread_id = thread_index_in_threadgroup;
const uint simd_group = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const size_t base = size_t(token) * WIDTH;
const uint col = thread_id * 4;

threadgroup float partials[STREAMS][SIMD_GROUPS];
threadgroup vec<T, 4> normalized[WIDTH / 4];
float4 values[STREAMS];
const device T* branch_row = branch + size_t(token) * HIDDEN + col;
const float4 addend = float4(*reinterpret_cast<const device vec<T, 4>*>(branch_row));

// Match MLX's row reduction: four consecutive squares per thread,
// then simd_sum within and across the 16 SIMD groups.
for (uint stream = 0; stream < STREAMS; ++stream) {
    const size_t address = base + stream * HIDDEN + col;
    const float4 x = float4(*reinterpret_cast<const device vec<T, 4>*>(residual + address));
    const float coefficient = float(previous_gate[size_t(token) * STREAMS + stream]);
    // The multiply rounds to the model dtype before the residual addition.
    const vec<T, 4> y = vec<T, 4>(x + float4(vec<T, 4>(addend * coefficient)));
    *reinterpret_cast<device vec<T, 4>*>(written + address) = y;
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
    reinterpret_cast<device vec<T, 4>*>(normed + base)[offset] = value;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Singleton QuantizedLinear uses one active SIMD group for all four rows.
// Keep the existing one-group-per-output schedule for gathered windows.
constexpr uint ROWS = GATHER_INJECT ? 1 : STREAMS;
const uint first_row = simd_group * ROWS;
if (first_row >= STREAMS) return;
T projected[ROWS];
hc_qmv<WIDTH, GATHER_INJECT>(
    reinterpret_cast<const threadgroup T*>(normalized),
    weights, scales, biases, first_row, lane, projected);
if (lane == 0) {
    for (uint r = 0; r < ROWS; ++r) {
        const T arg = projected[r] / T(STREAMS);
        injection[token * STREAMS + first_row + r] = T(2) * hc_sigmoid(arg);
    }
}
