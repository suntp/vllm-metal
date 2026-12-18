// SPDX-License-Identifier: Apache-2.0
// One SIMD group per 16x32 result. The 1025-row MLX Q8 reference
// splits K in half. Keep both accumulators in FP32 through the sum.
const uint tx = threadgroup_position_in_grid.x * 32;
const uint ty = threadgroup_position_in_grid.y * 16;
const short2 f = nax_gemm_coord(thread_index_in_simdgroup);
nax_gemm_acc low[2], high[2];
for (uint part=0; part<2; ++part) {
    low[part] = high[part] = nax_gemm_acc(0.f);
    for (uint k=part*4096; k<(part+1)*4096; k+=64) {
        float4 s,b;
#pragma unroll
        for (uint i=0; i<4; ++i) {
            uint g=(tx+f.y+i*8)*128+k/64;
            s[i]=scales[g];
            b[i]=biases[g];
        }
#pragma unroll
        for (uint t=0; t<4; ++t) {
            uint offset=k+t*16+f.x;
            vec<bfloat,8> a, left, right;
#pragma unroll
            for (uint h=0; h<2; ++h) {
                const uint row=ty+f.y+8*h;
                const bfloat4 v=row<Rows ? *(device const bfloat4*)(x+row*8192+offset) : bfloat4(0);
                for (uint j=0; j<4; ++j) a[4*h+j]=v[j];
            }
#pragma unroll
            for (uint h=0; h<4; ++h) {
                uint packed=weights[(tx+f.y+h*8)*2048+offset/4];
                const bfloat4 v=bfloat4(s[h]*float4(as_type<uchar4>(packed))+b[h]);
                for (uint j=0; j<4; ++j) {
                    if (h<2) left[4*h+j]=v[j];
                    else right[4*(h-2)+j]=v[j];
                }
            }
            nax_gemm_mma<bfloat>(low[part],high[part],a,left,right);
        }
    }
}
for(uint h=0;h<2;++h) {
    const uint row=ty+f.y+8*h;
    if (row>=Rows) continue;
    for (uint j=0; j<4; ++j) {
        uint i=4*h+j;
        uint p=row*256+tx+f.x+j;
        out[p]=bfloat(low[0][i]+low[1][i]);
        out[p+16]=bfloat(high[0][i]+high[1][i]);
    }
}
