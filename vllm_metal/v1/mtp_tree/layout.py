# SPDX-License-Identifier: Apache-2.0
"""Expand conditional MTP candidates into request-major Metal trees."""

from functools import cache

import mlx.core as mx

from .tree import MAX_TREE_ROWS


@cache
def _accept():
    return mx.fast.metal_kernel(
        name="mtp_accept",
        input_names=["decisions", "bounds", "parents", "tokens", "limits", "stops"],
        output_names=["paths", "final", "result"],
        source="""
            uint b=threadgroup_position_in_grid.x;
            uint lane=thread_index_in_simdgroup;
            uint start=bounds[b], n=bounds[b+1]-start;
            uint row=start;
            uint off=b*(Width+1);
            int emitted=0;
            for(uint i=0;i<min(n,uint(limits[b]));++i){
                int token=decisions[row];
                if(lane==0){
                    paths[start+i]=int(row);
                    result[off+i+1]=token;
                }
                emitted++;
                bool stop=false;
                for(uint j=0;j<Stops;++j)stop |= stops[b*Stops+j]==token;
                if(stop || i+1==min(n,uint(limits[b])))break;
                bool match=lane>0 && lane<n && parents[start+lane]==row-start && tokens[start+lane]==token;
                uint child=simd_min(match?lane:32u);
                if(child==32)break;
                row=start+child;
            }
            if(lane>=uint(emitted) && lane<n)paths[start+lane]=int(start+lane);
            if(lane>=uint(emitted) && lane<Width)result[off+lane+1]=-1;
            if(lane==0){final[b]=int(row);result[off]=emitted;}
        """,
    )


def walk(decisions, bounds, parents, tokens, width, limits, stops):
    batch = limits.shape[0]
    return _accept()(
        inputs=[decisions, bounds, parents, tokens, limits, stops],
        template=[("Width", width), ("Stops", stops.shape[1])],
        grid=(batch * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[decisions.shape, (batch,), (batch, width + 1)],
        output_dtypes=[mx.int32] * 3,
    )


@cache
def _indices():
    # A four-row tree completes at most one block of four index keys.
    return mx.fast.metal_kernel(
        name="mtp_branch_indices",
        input_names=["paths", "offsets"],
        output_names=["fork", "ends", "groups", "windows", "lengths", "conv3", "conv9"],
        source="""
          const uint node=thread_position_in_grid.x;
          if(node>=Rows)return;
          const uint req=node/4;
          const uint prefix=uint(offsets[req]);
          const uint tail=prefix%4;
          uint bits=uint(paths[node]);
          const uint n=popcount(bits);
          groups[node]=int(prefix/4);
          ends[node]=int(prefix+n);
          if(node==0)lengths[0]=Cols;
          lengths[node+1]=prefix/4;
          fork[node*17]=int(prefix);
          for(uint j=0;j<16;j++)fork[node*17+j+1]=0;
          for(uint j=0;j<7;j++)windows[node*7+j]=j<tail?int(req*3+j):0;
          for(uint j=0;j<4-n;j++)conv3[node*4+j]=int(3*req+n-1+j);
          for(uint j=0;j<10-n;j++)conv9[node*10+j]=int(9*req+n-1+j);
          for(uint j=0;j<n;j++){
              const uint i=req*4+ctz(bits);
              bits&=bits-1;
              fork[node*17+1+j]=int(i);
              windows[node*7+tail+j]=int(3*(Rows/4)+i);
              conv3[node*4+4-n+j]=int(3*(Rows/4)+i);
              conv9[node*10+10-n+j]=int(9*(Rows/4)+i);
          }
        """,
    )


def branch_indices(ancestry, offsets):
    n = ancestry.size
    if n != len(offsets) * 4:
        raise ValueError("Expected four rows per request")
    cols = ((max(offsets) // 4 + 256) // 256) * 256
    return device_indices(ancestry, mx.array(offsets, mx.int32), cols)


def device_indices(ancestry, offsets, cols):
    n = ancestry.size
    fork, ends, groups, windows, lengths, gdn, ple = _indices()(
        inputs=[ancestry, offsets],
        template=[("Rows", n), ("Cols", cols)],
        grid=(n, 1, 1),
        threadgroup=(min(128, n), 1, 1),
        output_shapes=[(n, 17), (n,), (n,), (n, 7), (n + 1,), (n, 4), (n, 10)],
        output_dtypes=[mx.int32] * 4 + [mx.uint32, mx.int32, mx.int32],
    )
    return (
        (fork, ends, groups, windows, lengths, mx.arange(n, dtype=mx.int32)),
        cols,
    ), {3: gdn, 9: ple}


@cache
def _forest():
    """Expand one request per SIMD group, one independent node per lane."""
    return mx.fast.metal_kernel(
        name="qwen4_forest_metadata",
        input_names=["prefixes", "bounds", "masks", "ncols"],
        output_names=[
            "fork",
            "ends",
            "groups",
            "windows",
            "lengths",
            "conv3",
            "conv9",
            "closing",
        ],
        source="""
            const int r=threadgroup_position_in_grid.x;
            const int base=bounds[r], row=base+thread_index_in_simdgroup;
            if(row>=bounds[r+1])return;
            const int batch=prefixes_shape[0], p=prefixes[r], tail=p%4;
            uint bits=uint(masks[row]);
            int path[16];
            const int n=popcount(bits);
            const int full=(tail+n)/4, skip=max(0,full-1);
            fork[17*row]=p;
            for(int i=0;i<16;i++){
                path[i]=i<n ? base+int(ctz(bits)) : 0;
                fork[17*row+i+1]=path[i];
                bits &= bits-1;
            }
            if(!row) lengths[0]=ncols[0];
            lengths[row+1]=p/4;
            ends[row]=p+n;
            groups[row]=p/4+skip;
            for(int i=0;i<Span;i++)
                closing[row*Span+i]=i<full ? path[4*i+3-tail] : row;
            for(int i=0;i<7;i++){
                const int pos=4*skip+i;
                windows[row*7+i]=pos<tail ? r*3+pos :
                    pos<tail+n ? batch*3+path[pos-tail] : 0;
            }
            for(int i=0;i<4;i++){
                const int j=n-4+i;
                conv3[row*4+i]=j<0 ? (r+1)*3+j : batch*3+path[j];
            }
            for(int i=0;i<10;i++){
                const int j=n-10+i;
                conv9[row*10+i]=j<0 ? (r+1)*9+j : batch*9+path[j];
            }
        """,
    )


def forest_indices(tree):
    """Use the same ancestry for QSA, GDN and PLE, including ragged windows."""
    offsets = [s.cache_start_pos for s in tree.segments]
    if not tree.widths or min(tree.widths) < 1 or max(tree.widths) > MAX_TREE_ROWS:
        raise ValueError("Tree paths require between one and sixteen input rows")
    n = len(tree.paths)
    blocks = [(p % 4 + w) // 4 for p, w in zip(offsets, tree.widths, strict=True)]
    span = max(1, max(blocks))
    end = max(p + w for p, w in zip(offsets, tree.widths, strict=True))
    cols = max(512, ((end // 4 + span + 255) // 256) * 256)
    fork, ends, groups, windows, lengths, gdn, ple, closing = _forest()(
        inputs=[
            mx.array(offsets, mx.int32),
            tree.bounds,
            tree.ancestors,
            mx.array([cols], mx.uint32),
        ],
        template=[("Span", span)],
        grid=(32 * len(offsets), 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (n, 17),
            (n,),
            (n,),
            (n, 7),
            (n + 1,),
            (n, 4),
            (n, 10),
            (n, span),
        ],
        output_dtypes=[mx.int32] * 4 + [mx.uint32] + [mx.int32] * 3,
    )
    layout = (fork, ends, groups, windows, lengths, mx.arange(n, dtype=mx.int32))
    if any(w % 4 for w in tree.widths):
        from vllm_metal.attention.impls.qsa_paged_scores import verify_chunks

        layout = (*layout, verify_chunks(tree.widths))
    return (layout, cols), {3: gdn, 9: ple}, closing, blocks
