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

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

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

// The MLX NAX 64x64 quantized matmul uses 64-wide K groups.
// ---- MLX steel/gemm/nax.h: 16x16 fragments and the 16x32x16 matmul ------
inline short2 nax_gemm_coord(ushort lane) {
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

typedef vec<float, 8> nax_gemm_acc;

// BaseNAXFrag::mma: C[0..1] += A * B[0..1]^T over one 16-deep K slice.
template <typename T>
inline void nax_gemm_mma(
    thread nax_gemm_acc& c0,
    thread nax_gemm_acc& c1,
    thread const vec<T, 8>& a,
    thread const vec<T, 8>& b0,
    thread const vec<T, 8>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_a[i] = a[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
  }
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  _Pragma("clang loop unroll(full)")
  for (short i = 0; i < 8; i++) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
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

template <typename T, int LD>
inline vec<T, 8> nax_gemm_load_weight(const threadgroup T* src, short2 fc) {
  vec<T, 8> v;
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < 2; r++) {
    const vec<T, 4> q =
        *(const threadgroup vec<T, 4>*)(src + (fc.y + r * 8) * LD + fc.x);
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
