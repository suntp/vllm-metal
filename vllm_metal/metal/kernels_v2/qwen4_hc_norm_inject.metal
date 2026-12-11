// SPDX-License-Identifier: Apache-2.0

// Fuse grouped RMSNorm and affine8 injection for Qwen4-35B prefill.
constexpr uint HIDDEN = 2048;
constexpr uint STREAMS = 4;
constexpr uint WIDTH = STREAMS * HIDDEN;
constexpr uint GROUP_SIZE = 64;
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

// MLX's gathered QMV uses four adjacent affine8 values per lane for the
// four-output injector. Reuse the normalized stream values in threadgroup memory.
if (simd_group >= STREAMS) return;
const device uchar* packed =
    reinterpret_cast<const device uchar*>(weights) + simd_group * WIDTH;
const device T* s = scales + simd_group * (WIDTH / GROUP_SIZE);
const device T* b = biases + simd_group * (WIDTH / GROUP_SIZE);
float accum = 0.0f;
for (uint start = 4 * lane; start < WIDTH; start += 128) {
    const vec<T, 4> row = normalized[start / 4];
    float sum = 0.0f;
    float dot = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        const float value = float(row[i]);
        sum += value;
        dot += value * packed[start + i];
    }
    accum += float(s[start / GROUP_SIZE]) * dot + sum * float(b[start / GROUP_SIZE]);
}
const float projected = simd_sum(accum);
if (lane == 0) {
    const T arg = T(projected) / T(STREAMS);
    const auto tail = 1 / (1 + metal::precise::exp(metal::abs(arg)));
    const T sigmoid = arg < 0 ? tail : 1 - tail;
    injection[token * STREAMS + simd_group] = T(2) * sigmoid;
}
