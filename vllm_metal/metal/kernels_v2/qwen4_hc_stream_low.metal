// SPDX-License-Identifier: Apache-2.0 AND MIT
// The included qwen4_hc_qmv header contains the Apple MIT notice.
// Use MLX affine qmv_wide's eight-lane group reduction at K=8192.
// Decode each weight once per tile of two, four or eight input rows.
// Four additional SIMD groups per row compute the stream injection gates.
#pragma clang fp reassociate(off)
#pragma clang fp contract(on)
uint first=threadgroup_position_in_grid.y*Rows;
uint sg=threadgroup_position_in_grid.x;
uint lane=thread_index_in_simdgroup;
if(sg>=64){
    uint i=sg-64;
    uint stream=i%4, t=first+i/4;
    bfloat16_t v[1];
    hc_qmv<8192,true>(x+t*8192,iw,isc,ib,stream,lane,v);
    if(!lane)injection[t*4+stream]=bfloat(2)*hc_sigmoid(v[0]/bfloat(4));
    return;
}
uint row=sg*4+lane/8;
float total[Rows]={};
for(uint g=lane%8;g<128;g+=8){
    uint idx=row*128+g;
    float s=sc[idx],b=bias[idx];
    for(uint chunk=0;chunk<64;chunk+=8){
        auto ptr=(device const uchar*)w+idx*64+chunk;
        // Each chunk starts at a multiple of eight elements. Preserve
        // the same sequence of FP32 partial sums for both tile sizes.
        vec<uchar, 8> packed;
        if constexpr (Rows >= 4)
            packed = *reinterpret_cast<device const vec<uchar, 8>*>(ptr);
        float vals[8];
        for (int i = 0; i < 8; ++i)
            vals[i] = s * (Rows >= 4 ? packed[i] : ptr[i]) + b;
        for (int r = 0; r < Rows; ++r) {
            float partial = 0;
            const auto src = x + (first + r) * 8192 + g * 64 + chunk;
            vec<bfloat, 8> v;
            if constexpr (Rows >= 4)
                v = *reinterpret_cast<device const vec<bfloat, 8>*>(src);
            for (int i = 0; i < 8; ++i)
                partial += float(Rows >= 4 ? v[i] : src[i]) * vals[i];
            total[r] += partial;
        }
    }
}
for(int r=0;r<Rows;r++){
    float y=total[r];
    y+=simd_shuffle_down(y,4);
    y+=simd_shuffle_down(y,2);
    y+=simd_shuffle_down(y,1);
    if(lane%8==0){
        bfloat arg=bfloat(y)/bfloat(4);
        low[(first+r)*256+row]=arg*hc_sigmoid(arg);
    }
}
