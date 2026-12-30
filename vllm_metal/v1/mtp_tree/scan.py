# SPDX-License-Identifier: Apache-2.0
"""FP32 GDN verification with one delta per node and output channel."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx

# Each SIMD group owns adjacent rows of the state matrix. A sibling
# resumes from the committed state plus the ancestors' rank-one updates.
_BODY = r"""
    const uint b=thread_position_in_grid.z;
    const uint hv=thread_position_in_grid.y;
    const uint hk=hv/2;
    const uint d=(thread_position_in_grid.x>>5)*Channels;
    const uint l=thread_index_in_simdgroup;
    const uint vi=hv*128+d;
    const uint si=(b*4096+vi)*128+l*4;

#ifdef PAGED_TREE
    // Read only the current lane from a possibly strided, multi-GiB pool.
    const ulong at=ulong(slots[b])*src_strides[0]+ulong(vi)*128+l*4;
#else
    const ulong at=si;
#endif
    float4 base[Channels];
    #pragma unroll
    for(uint c=0;c<Channels;++c)
        base[c]=*(device const float4*)(src+at+c*128);
"""

# The first path starts at a saved root, so skip that update. An
# additional path starts at the preceding selection, including its root.
_RESTORE = r"""
    {
        uint remaining=uint(PREFIXchosen[b]) & MASK;
        while(remaining){
            const uint t=uint(PREFIXbounds[b])+ctz(remaining);
            remaining&=remaining-1;
            const uint ki=(t*16+hk)*128+l*4;
            float4 key=float4(*(device const bfloat4*)(PREFIXk+ki));
            float decay=float(PREFIXg[t*32+hv]);
            #pragma unroll
            for(uint c=0;c<Channels;++c)
                base[c]=fma(key,float4(PREFIXdelta[t*4096+vi+c]),base[c]*decay);
        }
    }
"""
_SCAN = r"""
#ifdef SINGLE_TREE
    constexpr uint first = 0;
#else
    const uint first=uint(bounds[b]);
    const uint n=uint(bounds[b+1])-first;
#endif
#ifndef LINEAR_CHAIN
    float4 states[Width][Channels];
#endif
    #pragma unroll
    for(uint i=0;i<Width;++i){
#ifndef SINGLE_TREE
        if(i>=n)break;
#endif
        uint r=first+i;
#ifndef LINEAR_CHAIN
        uint path=paths[r];
        uint parent=i ? 31u-clz(uint(path)&((1u<<i)-1u)) : 0;
#endif
        const uint qi=(r*16+hk)*128+l*4;
        float4 q4=float4(*(device const bfloat4*)(q+qi));
        float4 k4=float4(*(device const bfloat4*)(k+qi));
        float decay=float(g[r*32+hv]),gain=float(beta[r*32+hv]);
        #pragma unroll
        for(uint c=0;c<Channels;++c){
#ifdef LINEAR_CHAIN
            float4 state=base[c]*decay;
#else
            float4 state=(i?states[parent][c]:base[c])*decay;
#endif
            uint offset=r*4096+vi+c;
            float value=(float(v[offset])-simd_sum(dot(state,k4)))*gain;
            state+=value*k4;
#ifdef LINEAR_CHAIN
            base[c]=state;
#else
            states[i][c]=state;
#endif
            #ifndef DEFER_ROOT
            if(!i)*(device float4*)(root+si+c*128)=state;
            #endif
            float out=simd_sum(dot(state,q4));
            if(!l){
                delta[offset]=value;
                y[offset]=T(out);
            }
        }
    }
"""
_COMMIT = "*(device float4*)(dest+si)=base[0];"
_PATH = ("bounds", "k", "g", "delta", "chosen")


@lru_cache(12)
def _kernel(
    commit,
    paged=False,
    resume=False,
    *,
    defer=False,
    carry=False,
    single=False,
    linear=False,
):
    mode = "commit" if commit else "resume" if resume else "pages" if paged else "start"
    names = ["src", "bounds", "k", "g"]
    names += ["delta", "chosen"] if commit else ["paths", "q", "v", "beta"]
    outputs = ["dest"] if commit else ["y", "delta"]
    source = _BODY
    if linear:
        source = "#define LINEAR_CHAIN 1\n" + source
        mode += "_linear"
    if single:
        source = "#define SINGLE_TREE 1\n" + source
        mode += "_single"
    if paged:
        names.append("slots")
        source = "#define PAGED_TREE 1\n" + source
    if commit:
        source = "#define Channels 1\n" + source
    elif defer:
        source = "#define DEFER_ROOT 1\n" + source
        mode += "_defer"
    else:
        outputs.append("root")
    if resume:
        names.extend("old_" + key for key in _PATH)
    if carry:
        names.extend("prior_" + key for key in _PATH)
        source += _RESTORE.replace("PREFIX", "prior_").replace("MASK", "~1u")
        mode += "_carry"
    if commit or resume:
        source += _RESTORE.replace("PREFIX", "old_" if resume else "").replace(
            "MASK", "~0u" if carry else "~1u"
        )
    return mx.fast.metal_kernel(
        name="qwen4_forest_" + mode,
        input_names=names,
        output_names=outputs,
        source=source + (_COMMIT if commit else _SCAN),
        ensure_row_contiguous=not paged,
    )


@dataclass(frozen=True, slots=True)
class TreeTape:
    """Keep a single anchor slab and the path's compact rank-one corrections."""

    first: mx.array
    bounds: mx.array
    k: mx.array
    g: mx.array
    delta: mx.array
    chosen: mx.array
    prior: TreeTape | None = None

    @property
    def updates(self):
        return [self.bounds, self.k, self.g, self.delta, self.chosen]

    @property
    def inputs(self):
        args = [self.first, *self.updates]
        if self.prior is not None:
            args.extend(self.prior.updates)
        return args

    def resolve(self):
        return _kernel(True, carry=self.prior is not None)(
            inputs=self.inputs,
            output_shapes=[self.first.shape],
            output_dtypes=[mx.float32],
            **_launch(self.first),
        )[0]


def _launch(src):
    return {
        "grid": (4096, 32, src.shape[0]),
        "threadgroup": (256, 1, 1),
        "stream": mx.gpu,
    }


@lru_cache(1)
def _deferred_kernels():
    from vllm_metal.metal import _read_v2_metal_source

    return (
        mx.fast.metal_kernel(
            name="qwen4_tree_basis",
            input_names=["bounds", "paths", "q", "k", "g", "beta"],
            output_names=["basis"],
            source=_read_v2_metal_source("qwen4_tree_basis.metal"),
        ),
        mx.fast.metal_kernel(
            name="qwen4_tree_apply",
            input_names=[
                "src",
                "bounds",
                "v",
                "basis",
                *("old_" + key for key in _PATH),
            ],
            output_names=["y", "delta"],
            source=_read_v2_metal_source("qwen4_tree_apply.metal"),
        ),
    )


def _deferred_scan(previous, bounds, k, g, paths, q, v, beta, width):
    """Project all branches from one FP32 state without writing a new root.

    For each node, walk its ancestors in reverse. Transform a query u for
    a node with decay g and update gain beta into g * (u - beta * (u.k) k).
    The coefficient of that node's value is beta * (u.k). The same
    substitution on the innovation gives the compact replay tape.
    """
    prepare, project = _deferred_kernels()
    lanes = bounds.size - 1
    rows = 4 if width <= 4 else 8
    template = [("Rows", rows)]
    # Each column combines a 128-wide state with at most eight input values.
    basis = prepare(
        inputs=[bounds, paths, q, k, g, beta],
        template=template,
        output_shapes=[(lanes, 32, rows, 2, 136)],
        output_dtypes=[mx.float32],
        grid=(rows * 32, 32, lanes),
        threadgroup=(32, 1, 1),
        stream=mx.gpu,
    )[0]
    return project(
        inputs=[previous.first, bounds, v, basis, *previous.updates],
        template=template,
        output_shapes=[v.shape, v.shape],
        output_dtypes=[v.dtype, mx.float32],
        grid=(512, 32, lanes),
        threadgroup=(64, 1, 1),
        stream=mx.gpu,
    )


def scan(
    src,
    bounds,
    k,
    g,
    paths,
    q,
    v,
    beta,
    slots=None,
    *,
    width=4,
    previous=None,
    retain=False,
    defer_root=True,
    linear=False,
):
    lanes = bounds.size - 1
    shape = (lanes, 32, 128, 128)
    if (
        src.shape[1:] != (32, 128, 128)
        or src.dtype != mx.float32
        or q.shape != k.shape
        or k.shape != (1, paths.size, 16, 128)
        or width > 16
        or q.dtype != mx.bfloat16
        or k.dtype != mx.bfloat16
    ):
        raise ValueError("MTP tree GDN requires bounded BF16 rows per FP32 state")
    inputs = [bounds, k, g, paths, q, v, beta]
    if slots is not None:
        inputs = [mx.contiguous(x) for x in inputs] + [slots]
    if previous is not None:
        if slots is not None or previous.first.shape != shape:
            raise ValueError("Invalid compact tree input")
        src = previous.first
        inputs.extend(previous.inputs[1:])
    # A single contiguous replay can amortize the ancestor walk across
    # adjacent state channels. Keep the original grid for ragged batches.
    channels = 2 if previous is not None and lanes == 1 else 1
    # Retain at most two selections. Materialize the next root once the
    # second is consumed, or whenever a caller requires a full state.
    carry = previous is not None and previous.prior is not None
    defer = defer_root and retain and previous is not None and not carry
    if (
        defer
        and width <= 8
        and v.dtype == mx.bfloat16
        and previous.k.dtype == mx.bfloat16
    ):
        results = _deferred_scan(previous, bounds, k, g, paths, q, v, beta, width)
    else:
        # A full single tree has no ragged lane. Spread its state across
        # independent SIMD groups to shorten the recurrent dependency chain.
        single = carry and lanes == 1 and paths.size == width
        if single:
            channels = 1
        results = _kernel(
            False,
            slots is not None,
            previous is not None,
            defer=defer,
            carry=carry,
            single=single,
            linear=linear,
        )(
            inputs=[src, *inputs],
            template=[("T", v.dtype), ("Width", width), ("Channels", channels)],
            output_shapes=[v.shape, v.shape] + ([] if defer else [shape]),
            output_dtypes=[v.dtype, mx.float32] + ([] if defer else [mx.float32]),
            grid=(4096 // channels, 32, lanes),
            threadgroup=(256, 1, 1),
            stream=mx.gpu,
        )

    y, dx = results[:2]
    root = src if defer else results[2]

    def commit(chosen):
        tape = TreeTape(root, bounds, k, g, dx, chosen, previous if defer else None)
        return tape if retain else tape.resolve()

    return y, commit


@lru_cache(2)
def _branch_conv(joint=False):
    from vllm_metal.metal import _read_v2_metal_source

    return mx.fast.metal_kernel(
        name="qwen4_gdn_tree_inputs" if joint else "qwen4_gdn_tree_conv",
        input_names=["input", "past", "weight", "paths"]
        + (["hidden", "ab_w", "ab_s", "ab_b", "dt_bias", "a_log"] if joint else []),
        output_names=["queries", "keys", "values"]
        + (["decay", "beta"] if joint else []),
        header=_read_v2_metal_source("qwen4_gdn_common.metal")
        + (
            "\n#define JOINT_GATES\n" + _read_v2_metal_source("qwen4_gdn_gates.metal")
            if joint
            else ""
        ),
        source="""
            const uint head = thread_position_in_grid.x / 32;
            const uint lane = thread_index_in_simdgroup;
            const uint node = thread_position_in_grid.y;
            #ifdef JOINT_GATES
            if(head>=64){
                const uint hv=head-64;
                float2 ab=gdn_project_ab(hidden,ab_w,ab_s,ab_b,node,hv,lane);
                if(!lane){
                    float2 pair=gdn_gates(T(ab.x),T(ab.y),dt_bias[hv],a_log[hv]);
                    decay[node*32+hv]=pair.x;
                    beta[node*32+hv]=T(pair.y);
                }
                return;
            }
            #else
            constexpr uint RowStride=8192;
            #endif
            // Read the prefix length at dispatch so shrinking batches share a pipeline.
            const uint history = past_shape[0] * past_shape[1];
            T data[4];
            gdn_conv_l2<T,16,32,true,RowStride>(input, past, weight, values, data,
                0, 0, 0, node, head, lane, 0, false, paths+node*4, history);
            const uint i = node*2048+(head%16)*128+lane*4;
            for(uint j=0;j<4;++j) {
                if(head<16)queries[i+j]=data[j];
                else if(head<32)keys[i+j]=data[j];
                else values[(node*32+head-32)*128+lane*4+j]=data[j];
            }
        """,
    )


def branch_conv(mixed, past, weight, paths):
    n = mixed.shape[1]
    return _branch_conv()(
        inputs=[mixed, past, weight, paths],
        template=[("T", mixed.dtype)],
        grid=(32 * 64, n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, n, h, 128) for h in (16, 16, 32)],
        output_dtypes=[mixed.dtype] * 3,
    )


@lru_cache(1)
def _selected_conv_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_tree_conv_tail",
        input_names=["mixed", "past", "paths", "final"],
        output_names=["out"],
        ensure_row_contiguous=False,
        source="""
        const uint col=thread_position_in_grid.x*4;
        const uint j=thread_position_in_grid.y;
        const uint b=thread_position_in_grid.z;
        const uint prefix=past_shape[0]*past_shape[1];
        const uint index=paths[final[b*final_strides[0]]*paths_strides[0]+(j+1)*paths_strides[1]];
        const device T* row=index<prefix ?
            past+(index/past_shape[1])*past_strides[0]+(index%past_shape[1])*past_strides[1] :
            mixed+(index-prefix)*mixed_strides[1];
        uint start=(b*past_shape[1]+j)*past_shape[2]+col;
        #pragma unroll
        for(uint h=0;h<4;++h) out[start+h]=row[(col+h)*(index<prefix?past_strides[2]:mixed_strides[2])];
        """,
    )


def selected_conv(mixed, past, paths, final):
    # A verification window can be a strided view of a joint projection.
    # Only the accepted tail needs to be copied to the next convolution.
    lanes, history, width = past.shape
    if width % 4 or mixed.dtype != past.dtype or mixed.shape[-1] != width:
        return mx.concatenate([past.flatten(0, 1), mixed[0]])[paths[final, 1:]]
    return _selected_conv_kernel()(
        inputs=[mixed, past, paths, final],
        template=[("T", past.dtype)],
        grid=(width // 4, history, lanes),
        threadgroup=(min(256, width // 4), 1, 1),
        output_shapes=[past.shape],
        output_dtypes=[past.dtype],
    )[0]


@lru_cache(1)
def _fusion_check():
    from vllm_metal.attention.impls.qwen4_verify import VerifyFusion

    return VerifyFusion("tree GDN joint input and gates")


def prepare_inputs(wrapper, step, conv, indices, ctx):
    """Use one bound QKV/Z projection. Keep gate reductions identical."""
    from vllm_metal import envs
    from vllm_metal.attention.impls.qwen4_verify import (
        MIN_MATRIX_ROWS,
        Q8_FRAGMENT_ROWS,
    )
    from vllm_metal.attention.impls.qwen4_verify_projection import _project_tiles

    inner = wrapper._inner
    x = step.x
    n = x.shape[1]

    def separate():
        mixed, z, a, b = wrapper._project_inputs(step)
        q, k, v = branch_conv(mixed, conv, inner.conv1d.weight, indices)
        g, beta = wrapper._compute_gates(a, b, step)
        return mixed, z, q, k, v, g, beta

    bank = inner.__dict__.get("_decode_input_bank")
    if (
        bank is None
        or bank.bindings is None
        or inner.training
        or not envs.VLLM_METAL_QWEN4_GDN_DECODE_INPUT_BANK
        or x.shape != (1, n, 2048)
        or x.dtype != mx.bfloat16
        or n < MIN_MATRIX_ROWS
        or ctx.qwen4_matrix_rows != n
        or bank.cuts != [8192, 12288, 12320]
        or not bank.bindings.matches(inner)
    ):
        return separate()

    def fused():
        cut = bank.cuts[1]
        w = [a[:cut] for a in bank.arrays]
        if ctx.qwen4_matrix_plan is not None and ctx.qwen4_matrix_plan.row_tiles > 1:
            # Keep each native reduction at its original output width. Joining
            # QKV and Z changes the selected K partitions on wider matrices.
            mixed = wrapper._project(inner.in_proj_qkv, x, step)
            z = wrapper._project(inner.in_proj_z, x, step)
            source = mixed
        elif n <= Q8_FRAGMENT_ROWS:
            mixed, z = _project_tiles(x, *w, split=bank.cuts[0])
            source = mixed
        else:
            source = mx.quantized_matmul(x, *w, group_size=64, bits=8)
            mixed = source[:, :, : bank.cuts[0]]
            z = mx.contiguous(source[:, :, bank.cuts[0] :])
        if not step.slim_qwen4:
            z = z.reshape(1, n, 32, 128)
        q, k, v, g, beta = _branch_conv(True)(
            inputs=[
                source,
                conv,
                inner.conv1d.weight,
                indices,
                x,
                *(a[cut:] for a in bank.arrays),
                inner.dt_bias,
                inner.A_log,
            ],
            template=[
                ("T", x.dtype),
                ("RowStride", source.shape[-1]),
            ],
            grid=(32 * 96, n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, n, h, 128) for h in (16, 16, 32)] + [(1, n, 32)] * 2,
            output_dtypes=[x.dtype] * 3 + [mx.float32, x.dtype],
        )
        return mixed, z, q, k, v, g, beta

    return _fusion_check().run(n, fused, separate, phase="verify")
