// SPDX-License-Identifier: Apache-2.0
const uint start=threadgroup_position_in_grid.y * 16 * MT;
const uint n=low_shape[1];
const uint col=threadgroup_position_in_grid.x*16;
const short2 f=nax_gemm_coord(thread_index_in_simdgroup);
nax_gemm_acc acc[MT][4]={};
#pragma clang loop unroll(disable)
for(uint k=0;k<256;k+=64) {
    float scale[8],bias[8];
    uint4 codes[8];
    #pragma unroll
    for(uint r=0;r<8;++r){
        const uint p=(col+f.y+8*(r%2)+2048*(r/2))*4+k/64;
        scale[r]=s[p];bias[r]=b[p];
        #pragma unroll
        for(uint t=0;t<4;++t)codes[r][t]=w[p*16+4*t+f.x/4];
    }
    #pragma unroll
    for(uint t=0;t<4;++t) {
        vec<bfloat,8> weight[4];
        #pragma unroll
        for(uint r=0;r<8;++r){
            float4 wt=scale[r]*qwen4_unpack_q8(codes[r][t])+bias[r];
            for(uint j=0;j<4;++j)weight[r/2][(r%2)*4+j]=bfloat(wt[j]);
        }
        #pragma unroll
        for(uint i=0;i<MT;++i) {
            vec<bfloat,8> a;
            for(uint h=0;h<2;++h){
                const uint row=start+16*i+8*h+f.y;
                bfloat4 v=row<n?*(device const bfloat4*)(low+row*256+k+16*t+f.x):bfloat4(0);
                for(uint j=0;j<4;++j)a[4*h+j]=v[j];
            }
            nax_gemm_mma<bfloat>(acc[i][0],acc[i][1],a,weight[0],weight[1]);
            nax_gemm_mma<bfloat>(acc[i][2],acc[i][3],a,weight[2],weight[3]);
        }
    }
}
#pragma unroll
for(uint i=0;i<MT;++i){
 for(uint h=0;h<2;++h){
    const uint row=start+16*i+8*h+f.y;
    if(row>=n)continue;
    bfloat4 sum(0);
    for(uint r=0;r<4;++r){
        const bfloat4 v=*(device const bfloat4*)(x+row*8192+2048*r+col+f.x);
        for(uint j=0;j<4;++j){
            const bfloat up=bfloat(acc[i][r][4*h+j]);
            const auto y=1/(1+metal::precise::exp(metal::abs(up)));
            const bfloat g=up<0?y:1-y;
            sum[j]+=bfloat(float(g)*float(v[j]));
        }
    }
    *(device bfloat4*)(mixed+row*2048+col+f.x)=sum*bfloat(0.25f);
 }
}
