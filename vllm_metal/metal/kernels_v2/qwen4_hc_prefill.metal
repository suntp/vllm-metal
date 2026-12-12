// SPDX-License-Identifier: Apache-2.0 AND MIT
// Adapted from oMLX #3982 (Copyright 2025 oMLX contributors).
// NAX tiling and quantized loads follow MLX (Copyright 2023-2025 Apple Inc.).
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Fuse the HC up projection with the four-stream weighted mean.
constexpr int BKP = 64 + 16 / sizeof(T);
constexpr int KG = R / 64;
constexpr int WIDTH = HC * H;
threadgroup T Ws[64 * BKP];
threadgroup T half01[64 * 16];
const int M = int(act_shape[0]);
const uint t = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const ushort lane = ushort(thread_index_in_simdgroup);
const int y_row = int(threadgroup_position_in_grid.y) * 64;
const int h0 = int(threadgroup_position_in_grid.x) * 16;
const int bi = int(t) / 2;
const int bj = (int(t) % 2) * 32;
const int wrow = (bi / 16) * H + h0 + (bi % 16);
const device uint8_t* wsrc =
    (const device uint8_t*)w + (size_t)wrow * R + bj;
const device T* ssrc = scales + (size_t)wrow * KG;
const device T* bsrc = biases + (size_t)wrow * KG;
threadgroup T* wdst = Ws + bi * BKP + bj;
const short tm = 32 * short(sg / 2);
const short tn = 32 * short(sg % 2);
const short2 fc = nax_gemm_coord(lane);
const int rows = M - (y_row + tm);
// An entirely inactive half tile still participates in all barriers.
const device T* xa = act + (size_t)(rows > 0 ? y_row + tm : 0) * R;
// This simdgroup's epilogue holds streams s0 and s0 + 1; their normed
// inputs are fetched before the K loop.
const int s0 = 2 * int(sg % 2);
vec<T, 4> xq[2][2][2];
for (short mm = 0; mm < 2; mm++) {
    for (short r = 0; r < 2; r++) {
        const int lr = mm * 16 + fc.y + r * 8;
        const int row = lr < rows ? y_row + tm + lr : 0;
        const device T* xr = xn + (size_t)row * WIDTH + h0 + fc.x;
        for (short nn = 0; nn < 2; nn++) {
            xq[mm][r][nn] = *(const device vec<T, 4>*)(xr + (s0 + nn) * H);
        }
    }
}
nax_gemm_acc C[2][2] = {{nax_gemm_acc(0), nax_gemm_acc(0)}, {nax_gemm_acc(0), nax_gemm_acc(0)}};
if (y_row + 64 <= M) {
    hc_gemm<T, BKP, true>(
        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
} else {
    hc_gemm<T, BKP, false>(
        C, xa, R, Ws + tn * BKP, wsrc, ssrc, bsrc, wdst, fc, rows);
}
float p[2][2][8];
for (short mm = 0; mm < 2; mm++) {
    for (short r = 0; r < 2; r++) {
        for (short nn = 0; nn < 2; nn++) {
            for (short c = 0; c < 4; c++) {
                const T up = static_cast<T>(C[mm][nn][r * 4 + c]);
                // Match MLX's Sigmoid functor, including the activation dtype.
                const auto y = 1 / (1 + metal::precise::exp(metal::abs(up)));
                const T g = up < 0 ? y : 1 - y;
                p[mm][nn][r * 4 + c] =
                    float(T(float(g) * float(xq[mm][r][nn][c])));
            }
        }
    }
}
if (s0 == 0) {
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            const int lr = mm * 16 + fc.y + r * 8;
            if (lr >= rows) continue;
            for (short c = 0; c < 4; c++) {
                const int e = r * 4 + c;
                half01[(tm + lr) * 16 + fc.x + c] = T(p[mm][0][e] + p[mm][1][e]);
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (s0 != 0) {
    for (short mm = 0; mm < 2; mm++) {
        for (short r = 0; r < 2; r++) {
            const int lr = mm * 16 + fc.y + r * 8;
            if (lr >= rows) continue;
            device T* op = mixed + (size_t)(y_row + tm + lr) * H + h0 + fc.x;
            for (short c = 0; c < 4; c++) {
                const int e = r * 4 + c;
                float acc = float(half01[(tm + lr) * 16 + fc.x + c]);
                acc = float(T(acc + p[mm][0][e]));
                acc = float(T(acc + p[mm][1][e]));
                op[c] = T(acc * (1.0f / float(HC)));
            }
        }
    }
}
