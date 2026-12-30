// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX m5_gather_qmm_nax for Qwen4 group-64 affine4 experts.
// Gate/up shares each original token load. Down reads the sorted activations.
constexpr int K = GATE_UP ? 2048 : 512;
constexpr int N = GATE_UP ? 512 : 2048;
constexpr int COLS = GATE_UP ? 32 : 64;
constexpr int BK = 128;
constexpr int LD = BK + 16 / sizeof(T);
constexpr int VALUES = 64;
constexpr int THREADS_PER_ROW = BK / VALUES;

// Sweep contiguous column tiles of the same expert before moving on.
const uint tile = threadgroup_position_in_grid.y / (N / COLS);
if (tile >= tile_count[0]) return;
const uint4 desc = ((const device uint4*)tiles)[tile];
const uint start = desc.x;
const uint expert = desc.y;
const int rows = int(desc.z);
const int col = (threadgroup_position_in_grid.y % (N / COLS)) * COLS;

const int tid = thread_index_in_threadgroup;
const int sg = simdgroup_index_in_threadgroup;
const short2 fc = nax_gemm_coord(ushort(thread_index_in_simdgroup));
const int tm = (sg / 2) * 32;
const int tn = (sg % 2) * 32;
const int live = clamp(rows - tm, 0, 32);

// A 32-column SIMD group holds adjacent 16-column gate and up fragments.
// For both projections 128 threads dequantize the shared 64 x 128 tile.
const int wr = tid / THREADS_PER_ROW;
const int wc = (tid % THREADS_PER_ROW) * VALUES;
const bool load_up = GATE_UP && ((wr / 16) & 1);
const int channel = GATE_UP ? (wr / 32) * 16 + wr % 16 : wr;
const size_t weight_row = size_t(expert) * N + col + channel;
const device uint* bank = load_up ? up_w : w;
const device T* scale = load_up ? up_s : scales;
const device T* bias = load_up ? up_b : biases;
threadgroup T weights[64 * LD];

// The final partial tile can reuse a valid row for inactive lanes: each
// matrix row is independent and only the live rows are stored.
uint input_base[2][2];
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
        const uint r = start + min(tm + i * 16 + h * 8 + fc.y, rows - 1);
        input_base[i][h] = (GATE_UP ? row_map[r] : r) * K + fc.x;
    }
}
nax_gemm_acc acc[2][2] = {};
#pragma clang loop unroll(disable)
for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wr < 64) {
#ifdef LANE_Q4
        const size_t group = lane_meta<K>(weight_row, k+wc);
#elif defined(TILED_Q4)
        // A 32-column by 128-input stripe carries two whole affine groups
        // per channel, adjacent in the order the threadgroup reads them.
        const size_t group = (weight_row / 32 * (K / 128) + k / 128) * 64
                           + (weight_row % 32) * 2 + wc / 64;
#else
        const size_t group = weight_row * (K / 64) + (k + wc) / 64;
#endif
        // Fold the binary16 subnormal expansion into one scale per
        // quantization group. The power of two is exact for the Q4 scale.
        const float s = float(scale[group]) * 0x1p24f;
        const float b = float(bias[group]);
        // Each lane reads one or two aligned runs of 32 affine4 codes.
#ifndef LANE_Q4
        const device uint4* src = (const device uint4*)(
            bank + group * 8);
        uint4 packed[VALUES / 32];
        #pragma clang loop unroll(full)
        for (int i = 0; i < VALUES / 32; ++i) packed[i] = src[i];
#endif

        #pragma clang loop unroll(full)
        for (int i = 0; i < VALUES / 8; ++i) {
#ifdef LANE_Q4
            uint base = k+wc+i*8;
            const uint word = uint(lane_run<K>(bank,weight_row,base))
                            | (uint(lane_run<K>(bank,weight_row,base+4)) << 16);
#else
            const uint word = packed[i / 4][i % 4];
#endif
            vec<T, 8> v;
            // Same binary16 subnormal expansion as qwen4_unpack_q8.
            // Keep alternating nibbles paired, then restore the original
            // K order before the shared BF16 tile is consumed by NAX.
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const uint p = word >> (4 * j);
                const float2 a = float2(as_type<half2>(p & 0x000f000fu));
                const float2 c = float2(as_type<half2>((p >> 8) & 0x000f000fu));
                const float4 q = float4(a, c) * s + b;
                v[j] = T(q.x);
                v[j + 4] = T(q.y);
                v[j + 2] = T(q.z);
                v[j + 6] = T(q.w);
            }
            *(threadgroup vec<T, 8>*)(weights + wr * LD + wc + i * 8) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) continue;
    #pragma clang loop unroll(disable)
    for (int offset = 0; offset < BK; offset += 32) {
        vec<T, 8> a[2][2], b[2][2];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (short h = 0; h < 2; ++h) {
                const device T* src = x + input_base[i][h] + k + offset;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 2; ++j) {
                    const vec<T, 4> v = *(const device vec<T, 4>*)(src + j * 16);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) a[i][j][4 * h + c] = v[c];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 2; ++j) {
                const int kk = offset + j * 16;
                b[i][j] = nax_gemm_load_weight<T, LD>(
                    weights + (tn + i * 16) * LD + kk, fc);
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                nax_gemm_mma<T>(acc[i][0], acc[i][1], a[i][j], b[0][j], b[1][j]);
            }
        }
    }
}

// Round gate and up separately before SiLU and the BF16 product.
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
        const int r = i * 16 + h * 8 + fc.y;
        if (r >= live) continue;
        device T* dst = out + size_t(start + tm + r) * N + col + fc.x;
        vec<T, 4> left, right;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const int e = 4 * h + j;
            const T first = T(acc[i][0][e]);
            const T second = T(acc[i][1][e]);
            if constexpr (GATE_UP) {
                const auto tail = 1 / (1 + metal::precise::exp(metal::abs(first)));
                const T sigmoid = first < 0 ? tail : 1 - tail;
                left[j] = T(first * sigmoid) * second;
            } else {
                left[j] = first;
                right[j] = second;
            }
        }
        *(device vec<T, 4>*)(dst + (GATE_UP ? tn / 2 : tn)) = left;
        if constexpr (!GATE_UP) {
            *(device vec<T, 4>*)(dst + tn + 16) = right;
        }
    }
}
