// SPDX-License-Identifier: Apache-2.0
// Build both linear forms: per-node output and recurrent update, relative
// to a single input state. The current anchor comes first in the mask.
const uint lane=thread_index_in_simdgroup;
const uint h=threadgroup_position_in_grid.y;
const uint b=threadgroup_position_in_grid.z;
const uint i=threadgroup_position_in_grid.x;
const uint first=bounds[b], n=bounds[b+1]-first;
const uint offset=((b*32+h)*Rows+i)*2*136;
const uint r=first+min(i,n-1);
const uint group=h/2;
const uint elem=(r*16+group)*128+4*lane;
float4 ad=-float(beta[r*32+h])*float(g[r*32+h])*float4(*(device const bfloat4*)(k+elem));
float4 aq=float4(*(device const bfloat4*)(q+elem));
float cd=lane==i?float(beta[r*32+h]):0.f,cq=0.f;
uint path=uint(paths[r]);
while(path){
    uint j=31-clz(path);
    path^=1u<<j;
    uint p=first+j;
    float4 key=float4(*(device const bfloat4*)(k+(p*16+group)*128+4*lane));
    float rate=beta[p*32+h],decay=g[p*32+h];
    float u=rate*simd_sum(dot(aq,key));
    aq=(aq-u*key)*decay;
    if(lane==j)cq=u;
    if(j!=i){
        float z=rate*simd_sum(dot(ad,key));
        ad=(ad-z*key)*decay;
        if(lane==j)cd=z;
    }
}
*(device float4*)(basis+offset+4*lane)=ad;
*(device float4*)(basis+offset+136+4*lane)=aq;
if(lane<8){
    basis[offset+128+lane]=cd;
    basis[offset+264+lane]=cq;
}
