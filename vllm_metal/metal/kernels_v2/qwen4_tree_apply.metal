// SPDX-License-Identifier: Apache-2.0
// One SIMD group maps eight output features to eight or sixteen coefficient
// columns. Each even column is the innovation and the odd one is the output.
const uint lane=thread_index_in_simdgroup;
const uint h=threadgroup_position_in_grid.y;
const uint b=threadgroup_position_in_grid.z;
const uint y0=thread_position_in_grid.x/32*8;
const uint rr=((lane>>2)&4)|((lane>>1)&3);
const uint cc=2*((lane>>2&2)|(lane&1));
const uint first=uint(bounds[b]), n=uint(bounds[b+1])-first;
const uint vi=h*128+y0+rr;
const uint stateRow=(b*4096+vi)*128;
const uint mat=(b*32+h)*Rows*2*136;
float2 state[16];
#pragma unroll
for(uint j=0;j<16;j++){
    state[j]=*(device const float2*)(src+stateRow+j*8+cc);
}
{
    uint selected=uint(old_chosen[b]) & ~1u;
    while(selected){
        uint token=uint(old_bounds[b])+ctz(selected);
        selected&=selected-1;
        const float rate=old_g[token*32+h];
        const float diff=old_delta[token*4096+vi];
        #pragma unroll
        for(uint j=0;j<16;j++){
            uint p=(token*16+h/2)*128+j*8+cc;
            float2 entry=float2(*(device const bfloat2*)(old_k+p));
            state[j]=fma(entry,float2(diff),state[j]*rate);
        }
    }
}

constexpr uint blocks=Rows/4;
simdgroup_float8x8 a,w,acc[blocks];
#pragma unroll
for(uint u=0;u<blocks;u++)acc[u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
#pragma clang loop unroll(full)
for(uint j=0;j<16;++j) {
    a.thread_elements()[0]=state[j].x;
    a.thread_elements()[1]=state[j].y;
    #pragma unroll
    for(uint u=0;u<blocks;++u){
        for(uint e=0;e<2;e++)w.thread_elements()[e]=basis[mat+(u*8+cc+e)*136+j*8+rr];
        simdgroup_multiply_accumulate(acc[u],a,w,acc[u]);
    }
}
for(uint e=0;e<2;e++){
    uint r=cc+e;
    a.thread_elements()[e]=r<n?float(v[(first+r)*4096+vi]):0.f;
}
#pragma unroll
for(uint u=0;u<blocks;u++){
    for(uint e=0;e<2;e++)w.thread_elements()[e]=basis[mat+(u*8+cc+e)*136+128+rr];
    simdgroup_multiply_accumulate(acc[u],a,w,acc[u]);
    uint local=u*4+cc/2;
    if(local<n){
       uint off=(first+local)*4096+vi;
       delta[off]=acc[u].thread_elements()[0];
       y[off]=bfloat(acc[u].thread_elements()[1]);
    }
}
