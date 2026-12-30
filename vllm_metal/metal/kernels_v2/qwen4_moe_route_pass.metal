// SPDX-License-Identifier: Apache-2.0
const uint tile = threadgroup_position_in_grid.y;
if (tile >= count[0]) return;
const uint4 desc = ((const device uint4*)tiles)[tile];
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint plane = threadgroup_position_in_grid.z;
constexpr uint G = I / (Teams * Gate);
constexpr uint D = H / (Teams * Down);
#ifdef CHAIN
const uint tid = thread_index_in_threadgroup;
device atomic_uint* state = marks + tile * (D + 1);
threadgroup uint last;
threadgroup uint transfer[D];
#endif
#ifndef DOWN_ONLY
if (plane < G) {
    const uint first = (plane * Teams + sg) * Gate;
    const AffineBank banks[] = {{gate_w, gate_s, gate_b}, {up_w, up_s, up_b}};
    auto read = [&](int m, uint k) {
        return float4(*(const device bfloat4*)(x + rows[desc.x+m] * H + k));
    };
    auto store = [&](int m, uint k, bfloat2 v) {
        const uint j = (desc.x + m) * I + first + k;
#ifdef CHAIN
        atomic_store_explicit(mid + j/2, as_type<uint>(v), memory_order_relaxed);
#else
        *(device bfloat2*)(mid + j) = v;
#endif
    };
    if (desc.z == 1) route_tile<Lane, H, Gate, 1>(banks, desc.y*I + first, lane, read, store);
    else route_tile<Lane, H, Gate, 2>(banks, desc.y*I + first, lane, read, store);
#ifdef CHAIN
    threadgroup_barrier(mem_flags::mem_device);
    if (!tid) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        last = atomic_fetch_add_explicit(state, 1u, memory_order_relaxed) == G - 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid < D)
        transfer[tid] = atomic_exchange_explicit(state + 1 + tid, 2u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
    // Bounded polling only. 1 hands the slice back to the final producer.
    if (!tid) {
        auto ready = state + 1 + plane - G;
        bool seen = false;
        for (uint t = 0; t < Polls && !seen; ++t)
            seen = atomic_load_explicit(ready, memory_order_relaxed) == 2;
        last = seen || atomic_exchange_explicit(ready, 1u, memory_order_relaxed) == 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
#else
    return;
#endif
}
#endif
#ifndef GATE_ONLY
#ifdef CHAIN
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
const uint start = plane < G ? 0 : plane-G;
const uint end = plane < G ? D : start+1;
#else
const uint start = plane, end = plane+1;
#endif
const AffineBank banks[] = {{down_w, down_s, down_b}};
#pragma clang loop unroll(disable)
for (uint part = start; part < end; ++part) {
#ifdef CHAIN
    if (plane < G && transfer[part] != 1) continue;
#endif
    const uint first = (part*Teams+sg)*Down;
    auto read = [&](int m, uint k) {
        uint j = (desc.x+m)*I+k;
#ifdef CHAIN
        return float4(float2(as_type<bfloat2>(atomic_load_explicit(mid+j/2, memory_order_relaxed))),
                      float2(as_type<bfloat2>(atomic_load_explicit(mid+j/2+1, memory_order_relaxed))));
#else
        return float4(*(const device bfloat4*)(mid+j));
#endif
    };
    auto store = [&](int m, uint k, bfloat2 v) {
        const uint j = (desc.x+m)*H + first + k;
#ifdef CHAIN
        atomic_store_explicit(out+j/2, as_type<uint>(v), memory_order_relaxed);
#else
        *(device bfloat2*)(out+j) = v;
#endif
    };
    if (desc.z == 1) route_tile<Lane, I, Down, 1>(banks, desc.y*H+first, lane, read, store);
    else route_tile<Lane, I, Down, 2>(banks, desc.y*H+first, lane, read, store);
}
#endif
