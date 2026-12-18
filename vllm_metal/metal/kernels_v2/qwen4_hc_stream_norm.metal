// SPDX-License-Identifier: Apache-2.0
// One 512-thread group per (token, stream). Keep the original four
// values per lane, followed by a reduction across sixteen SIMD groups.
constexpr uint HIDDEN = 2048;
constexpr uint STREAMS = 4;
const uint token = threadgroup_position_in_grid.z;
const uint stream = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint col = thread_index_in_threadgroup * 4;
const uint channel = stream * HIDDEN + col;
const uint offset = token * HIDDEN * STREAMS + channel;
const float4 x = float4(*reinterpret_cast<const device vec<T, 4>*>(residual + offset));
float4 b = float4(*reinterpret_cast<const device vec<T, 4>*>(branch + token * HIDDEN + col));
#ifdef WITH_EXPERTS
// Round both the shared product and the sum as in the uncombined graph.
const float4 v_shared = float4(*reinterpret_cast<const device vec<T, 4>*>(shared + token * HIDDEN + col));
const vec<T, 4> contribution = vec<T,4>(v_shared * float(alpha[token]));
b = float4(vec<T,4>(b + float4(contribution)));
#endif
const float4 w = float4(*reinterpret_cast<const device vec<T, 4>*>(weight + channel));
const vec<T, 4> delta = vec<T, 4>(b * float(gate[token * STREAMS + stream]));
const vec<T, 4> y = vec<T, 4>(x + float4(delta));
*reinterpret_cast<device vec<T, 4>*>(raw + offset) = y;
const float4 v = float4(y);
const float4 sq = v * v;
threadgroup float partials[16];
const float partial = simd_sum(((sq.x + sq.y) + sq.z) + sq.w);
if (lane == 0) partials[simdgroup_index_in_threadgroup] = partial;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(lane < 16 ? partials[lane] : 0.0f);
const float inv = metal::precise::rsqrt(total * (1.0f / 2048.0f) + eps[0]);
*reinterpret_cast<device vec<T, 4>*>(normed + offset) = vec<T, 4>((v * inv) * (1.0f + w));
