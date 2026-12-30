# SPDX-License-Identifier: Apache-2.0
"""Stable BF16 shortlist selection over promising vocabulary tiles."""

from functools import cache

import mlx.core as mx


@cache
def _select():
    return mx.fast.metal_kernel(
        name="qwen4_shortlist",
        input_names=["x", "tiles", "maxima"],
        output_names=["out"],
        source="""
        uint r=threadgroup_position_in_grid.x;
        uint lane=thread_index_in_simdgroup;
        uint simd=simdgroup_index_in_threadgroup;
        uint tid=thread_index_in_threadgroup;
        threadgroup atomic_uint count;
        threadgroup uint keys[256];
        threadgroup uint sums[8];
        if(tid==0)atomic_store_explicit(&count,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float floor_value=maxima[r*(V/256)+tiles[r*K+K-1]];
        auto index=[&](uint i){
            return i/256<K ? uint(tiles[r*K+i/256])*256+(i%256) : (V/256)*256+(i%256);
        };
        auto key=[&](uint i){
            bfloat v=x[r*V+index(i)];
            uint u=float(v)==0.f?0u:uint(as_type<ushort>(v));
            return ((u^((u&32768u)?65535u:32768u))<<16)|(65535u-i);
        };
        // The kth tile maximum lower-bounds the kth logit. The low
        // bits of the key preserve input order among BF16 ties.
        constexpr uint size=K*256+V%256;
        for(uint i=tid;i<size;i+=256){
            if(float(x[r*V+index(i)])>=floor_value){
                uint j=atomic_fetch_add_explicit(&count,1u,memory_order_relaxed);
                if(j<256)keys[j]=key(i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n=atomic_load_explicit(&count,memory_order_relaxed);
        if(n>256){
            // Fallback on repeated logits. Refine a unique key entirely on device.
            uint cutoff=0;
            for(int bit=31;bit>=0;--bit){
                uint trial=cutoff|(1u<<bit);
                uint votes=0;
                for(uint i=tid;i<size;i+=256)votes+=key(i)>=trial;
                uint part=simd_sum(votes);
                if(!lane)sums[simd]=part;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(simd_sum(lane<8?sums[lane]:0u)>=K)cutoff=trial;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if(!tid)atomic_store_explicit(&count,0,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=tid;i<size;i+=256){
                uint val=key(i);
                if(val>=cutoff)keys[atomic_fetch_add_explicit(&count,1u,memory_order_relaxed)]=val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            n=K;
        }
        if(tid<n){
            uint rank=0,own=keys[tid];
            for(uint j=0;j<n;++j)rank+=keys[j]>own;
            if(rank<K)out[r*K+rank]=int(index(65535u-(own&65535u)));
        }
        """,
    )


def shortlist_ids(x, tiles, maxima):
    rows, vocab = x.shape
    k = tiles.shape[1]
    return _select()(
        inputs=[x, tiles, maxima],
        template=[("K", k), ("V", vocab)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, k)],
        output_dtypes=[mx.int32],
    )[0]
