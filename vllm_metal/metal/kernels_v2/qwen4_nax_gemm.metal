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

// The MLX NAX 64x64 quantized matmul uses 64-wide K groups.
// Q8 bytes fit exactly in the low mantissa bits of a binary16 subnormal.
// Expand two bytes per conversion and undo the power-of-two shift in FP32.
inline float4 qwen4_unpack_q8(uint packed) {
  float4 code;
  code.xz = float2(as_type<half2>(packed & 0x00ff00ffu));
  code.yw = float2(as_type<half2>((packed >> 8) & 0x00ff00ffu));
  return code * 0x1p24f;
}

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
