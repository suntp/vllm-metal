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

template <typename T>
inline void hc_load_affine8(
    const device uint8_t* src, T scale, T bias, threadgroup T* dst) {
  const float s = float(scale);
  const float b = float(bias);
  for (int i = 0; i < 8; ++i) {
    uint word = ((const device uint32_t*)src)[i];
    vec<T, 4> values;
    for (int j = 0; j < 4; ++j) {
      values[j] = T(s * float((word >> (8 * j)) & 0xffu) + b);
    }
    *(threadgroup vec<T, 4>*)(dst + 4 * i) = values;
  }
}

// A fragment (rows fm, fm + 8; columns fn .. fn + 3) of a row-major device
// matrix; unless FULL, rows at or past `rows` read as zero (load_safe).
template <typename T, bool FULL>
inline vec<T, 8> hc_load_a(const device T* src, int ld, short2 fc, int rows) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const int row = fc.y + r * 8;
    vec<T, 4> q = vec<T, 4>(0);
    if (FULL || row < rows) {
      q = *(const device vec<T, 4>*)(src + row * ld + fc.x);
    }
    v[4 * r] = q[0];
    v[4 * r + 1] = q[1];
    v[4 * r + 2] = q[2];
    v[4 * r + 3] = q[3];
  }
  return v;
}

template <typename T, int BKP, bool FULL>
inline void hc_gemm(
    thread nax_gemm_acc (&C)[2][2],
    const device T* xa,
    int K,
    const threadgroup T* wt,
    const device uint8_t* wsrc,
    const device T* ssrc,
    const device T* bsrc,
    threadgroup T* wdst,
    short2 fc,
    int rows) {
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hc_load_affine8<T>(wsrc + k, ssrc[k / 64], bsrc[k / 64], wdst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(disable)")
    for (short kk1 = 0; kk1 < 64; kk1 += 32) {
      vec<T, 8> A[2][2];
      vec<T, 8> B[2][2];
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          const int remaining = rows - i * 16;
          A[i][j] = FULL || remaining > 0
              ? hc_load_a<T, FULL>(xa + (i * 16) * K + k + kk1 + j * 16,
                                   K, fc, remaining)
              : vec<T, 8>(0);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 2; i++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          B[i][j] = nax_gemm_load_weight<T, BKP>(wt + (i * 16) * BKP + kk1 + j * 16, fc);
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short mm = 0; mm < 2; mm++) {
        _Pragma("clang loop unroll(full)")
        for (short kk = 0; kk < 2; kk++) {
          nax_gemm_mma<T>(C[mm][0], C[mm][1], A[mm][kk], B[0][kk], B[1][kk]);
        }
      }
    }
  }
}
