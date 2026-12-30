# SPDX-License-Identifier: Apache-2.0
"""GPU candidate expansion and pooled lane allocation."""

from functools import cache

import mlx.core as mx

# The final reduction assigns one request to each SIMD lane.
MAX_POOLED_LANES = 32


@cache
def _expand(randomized, pooled):
    # Each SIMD lane owns one of the 16 successor ranks. Compute the
    # conditional probabilities of a parent just once, when it is added.
    return mx.fast.metal_kernel(
        name="qwen4_dflash_pooled"
        if pooled
        else "qwen4_dflash_frontier_random"
        if randomized
        else "qwen4_dflash_frontier",
        input_names=["ids", "edges", "scale", "bonus", "bias"]
        + (["noise"] if randomized else [])
        + (["limits"] if pooled else []),
        output_names=["out"] + (["vocab", "probs"] if randomized else []),
        header=("#define STOCHASTIC 1\n" if randomized else "")
        + ("#define POOLED 1\n" if pooled else ""),
        source="""
        #ifdef POOLED
        const uint batch=simdgroup_index_in_threadgroup;
        const uint lanes=limits_shape[0]-1;
        threadgroup int bids[32][Depth];
        #else
        const uint batch=threadgroup_position_in_grid.x;
        #endif
        const uint j=thread_index_in_simdgroup;
        const uint off=batch*Depth;
        float frontier[Depth], left[Depth], reach[Depth], raw[Depth];
        uint levels[Depth];
        #ifdef STOCHASTIC
        float lottery[Depth];
        #endif
        float mass=1.0f;
        uint rank=0,depth=0;
        for(uint i=0;i<Depth;++i){
            levels[i]=depth;
            float x=-INFINITY;
            if(j<16 && depth<Depth){
                x=edges[((off+depth)*16+rank)*16+j]*scale[batch];
                if(!depth && ids[off*16+j]==bonus[batch])x+=0.69314718f;
            }
            const float hi=simd_max(x);
            const float p=isfinite(x)?exp(x-hi):0.0f;
            float weight=p/max(1.e-20f,simd_sum(p));
            // Calibrate reachability only. Proposal draws and the probabilities
            // passed to rejection sampling retain the same distribution.
            float f=clamp(weight,1.e-6f,1.f-1.e-6f);
            float z=bias[Depth]*log(f/(1.f-f))+bias[depth];
            float hit=weight>0.f ? 1.f/(1.f+exp(-z)) : 0.f;
            raw[i]=weight;
            reach[i]=left[i]=mass;
            frontier[i]=weight>0.f ? mass*hit : -1.f;
            #ifdef STOCHASTIC
            if(j<16){
                uint u=(off+i)*16+j;
                probs[u]=weight;
                vocab[u]=ids[(off+depth)*16+j];
                lottery[i]=weight>0.f ? log(weight)+noise[u] : -INFINITY;
            }else lottery[i]=-INFINITY;
            #endif
            uint parent=0;
            float best=frontier[0];
            for(uint t=1;t<=i;++t)if(frontier[t]>best){
                parent=t;
                best=frontier[t];
            }
            mass=simd_max(j<16?best:-INFINITY);
            rank=simd_min(j<16 && best==mass?j:32u);
            parent=simd_shuffle(parent,ushort(rank));
            depth=levels[parent];
            // Sibling outcomes are mutually exclusive. Once one child is
            // funded, bound all later bids by the remaining parent mass.
            // Record the uncapped feature of the bid and its remaining
            // support. Neither depends on the identity of this draw.
            float feature=simd_shuffle(raw[parent],ushort(rank));
            float cap=reach[parent]>0.f ? left[parent]/reach[parent] : 0.f;
            left[parent]=max(0.f,left[parent]-mass);
            frontier[parent]=j==rank ? -1.f : min(frontier[parent],left[parent]);
            #ifdef STOCHASTIC
            // The bid is fixed before drawing the child. Do not prune by
            // the realised token: doing so would change the proposal law.
            float choice=simd_max(lottery[parent]);
            rank=simd_min(choice==lottery[parent]?j:32u);
            if(j==rank)lottery[parent]=-INFINITY;
            #endif
            if(j==rank){
                #ifdef POOLED
                bids[batch][i]=int(mass*10000000.0f);
                const uint dst=(off+batch+i)*4;
                #else
                const uint dst=(off+i)*4;
                #endif
                out[dst]=ids[(off+depth)*16+rank];
                out[dst+1]=int(parent);
                out[dst+2]=int(mass*10000000.0f);
                out[dst+3]=int(round(feature*65535.f)) |
                    (int(round(clamp(cap,0.f,1.f)*32767.f))<<16);
            }
            #ifdef STOCHASTIC
            // A sampled child can be much less likely than the rank used
            // to price this slot. Discount its descendants only after
            // publishing the irrevocable bid and its calibration feature.
            float drawn=simd_shuffle(raw[parent],ushort(rank));
            float confidence=clamp(drawn,1.e-6f,1.f-1.e-6f);
            float logit=bias[Depth]*log(confidence/(1.f-confidence))+bias[depth];
            mass=min(mass,reach[parent]/(1.f+exp(-logit)));
            #endif
            ++depth;
        }
        #ifdef POOLED
        // One SIMD group owns each request. Share bids only after the
        // proposal distributions are fixed, without a second dispatch.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(batch==0) {
            int used=0;
            int room=limits[lanes];
            int cap=j<lanes?limits[j]:0;
            int dst=(j*(Depth+1)+Depth)*4;
            for(int slot=0;slot<=room;++slot) {
                const int score=used<cap ? bids[j][used] : -1;
                const int best=simd_max(score);
                const uint winner=simd_min(score==best && best>=0 ? j:32u);
                used+=int(j==winner);
                if(j<lanes && slot>=room-2)out[dst+slot-room+2]=used;
            }
            if(j<lanes)out[dst+3]=cap;
        }
        #endif
        """,
    )


def frontier(
    ids, edges, scale, bonus, noise=None, bias=None, slope=1.0, allocation=None
):
    lanes, depth, k = ids.shape
    if k != 16 or depth < 2 or edges.shape != (lanes, depth, k, k):
        raise ValueError("Invalid DFlash2 conditional edge shape")
    sampled = noise is not None
    pooled = allocation is not None
    if pooled and (
        not sampled
        or not 1 < lanes <= MAX_POOLED_LANES
        or len(allocation) != lanes + 1
        or not 2 <= allocation[-1] <= lanes * depth
        or any(x < 0 or x > depth for x in allocation[:-1])
    ):
        raise ValueError("Invalid DFlash2 allocation")
    outputs = _expand(sampled, pooled)(
        inputs=[
            ids.astype(mx.int32),
            edges.astype(mx.float32),
            mx.array(scale, mx.float32),
            mx.array(bonus, mx.int32),
            mx.array([*(bias or [0.0] * depth), slope], mx.float32),
        ]
        + ([noise] if sampled else [])
        + ([mx.array(allocation, mx.int32)] if pooled else []),
        template=[("Depth", depth)],
        grid=(lanes * 32, 1, 1),
        threadgroup=(32 * lanes if pooled else 32, 1, 1),
        output_shapes=[(lanes, depth + int(pooled), 4)]
        + ([ids.shape, ids.shape] if sampled else []),
        output_dtypes=[mx.int32] + ([mx.int32, mx.float32] if sampled else []),
    )
    return outputs if sampled else outputs[0]
