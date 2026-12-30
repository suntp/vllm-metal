// SPDX-License-Identifier: Apache-2.0
// Shared MPP attention fragments adapted from MLX steel_attention_nax
// (MIT, Copyright © 2025 Apple Inc.).
// QK^T and PV use MPP 16x32x16 matmul2d operations. Q/K/V move directly from
// device memory to register fragments without threadgroup staging.
// relaxed_precision=true is required by the cooperative-tensor register layout
// mirrored in nax_coord(); it also truncates the fp32 P operand of PV.
//
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

typedef bfloat bfloat16_t;

template <typename T>
using nax_frag8 = metal::vec<T, 8>;

#define NAX_FINITE_MIN (-3.402823466e+38f)

// Lane -> (col base fn, row fm) inside a 16x16 fragment: each lane owns rows
// {fm, fm+8} x cols {fn..fn+3}, element i*4+j = (fm + i*8, fn + j).  Mirrors
// mlx BaseNAXFrag::get_coord; see the relaxed_precision note above for why
// this map is descriptor-dependent.
METAL_FUNC short2 nax_coord() {
  const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2{fn, fm};
}

// C[16x32] (two 16x16 frags) += A[16x16] @ B, one simdgroup.
//   TB=true : B frags are rows 0-15 / 16-31 of a (32 tokens x 16) tile (K^T)
//   TB=false: B frags are cols 0-15 / 16-31 of a (16 x 32) tile (V)
template <typename CT, typename AT, typename BT, bool TB>
METAL_FUNC void nax_mma(thread nax_frag8<CT>& Cn0, thread nax_frag8<CT>& Cn1,
                        const thread nax_frag8<AT>& A,
                        const thread nax_frag8<BT>& Bn0,
                        const thread nax_frag8<BT>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16,
      /*transpose_left=*/false, /*transpose_right=*/TB,
      /*relaxed_precision=*/true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<AT, BT, CT>();
  auto ct_b = op.template get_right_input_cooperative_tensor<AT, BT, CT>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>, CT>();
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

struct NaxMaxOp {
  METAL_FUNC static float apply(float a, float b) { return metal::max(a, b); }
};
struct NaxSumOp {
  METAL_FUNC static float apply(float a, float b) { return a + b; }
};

// Reduce each of the lane's 2 rows across the 4 lanes sharing it.  The row
// index depends only on lane bits {4,2,1}, so the 4 lanes of a row differ in
// bits {0,3} -> xor masks 1 then 8 (same butterfly as the tiled kernel).
template <typename Op>
METAL_FUNC void nax_row_reduce(const thread nax_frag8<float>& f,
                               thread float* vals) {
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    float r = Op::apply(Op::apply(f[i * 4 + 0], f[i * 4 + 1]),
                        Op::apply(f[i * 4 + 2], f[i * 4 + 3]));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(1)));
    r = Op::apply(r, simd_shuffle_xor(r, ushort(8)));
    vals[i] = Op::apply(vals[i], r);
  }
}
