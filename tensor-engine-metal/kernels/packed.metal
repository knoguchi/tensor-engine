#include <metal_stdlib>
using namespace metal;

inline ushort round_bf(float x) {
    uint u=as_type<uint>(x);
    return (u&0x7fffffff)>0x7f800000 ? ushort(0x7fc0) : ushort((u+0x7fff+((u>>16)&1))>>16);
}
kernel void pack_weights(device const float *a, device ushort *packed,
                         constant uint &unused, uint i [[thread_position_in_grid]]) {
    packed[i]=round_bf(a[i]);
}

kernel void packed_vector(device const ushort4 *a, device const float *b, device float *out,
                          constant ulong *p, uint tid [[thread_position_in_grid]]) {
    uint row=tid/32;
    if(row>=p[2]) return;
    ulong k=p[3];
    a+=(p[0]+row*k)/4;
    b+=p[1];
    float4 acc=0;
    for(ulong j=tid%32;j<k/4;j+=32){
        float4 w=as_type<float4>(uint4(a[j])<<16);
        float4 x=float4(b[4*j],b[4*j+1],b[4*j+2],b[4*j+3]);
        acc=fma(w,x,acc);
    }
    float sum=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(tid%32==0) out[row]=sum;
}

// Each SIMD group owns a 32x32 or 16x16 output. The last tile slides inward and
// stores just its own columns. No activation conversion buffer is needed.
template<uint N>
kernel void packed_product(device const ushort *a, device const float *b, device float *out,
                           constant ulong *p, uint tid [[thread_position_in_grid]]) {
    uint tile=tid/32, lane=tid%32;
    uint k=p[3], m=p[4], across=(m+N*8-1)/(N*8);
    uint row=tile/across*N*8, start=tile%across*N*8;
    if(row>=p[2]) return;
    uint col=min(start,m-N*8);
    uint r=((lane>>1)&3) | ((lane>>2)&4);
    uint c=((lane&1)<<1) | ((lane&8)>>1);
    a+=p[0];
    b+=p[1];
    simdgroup_float8x8 acc[N][N];
    for(uint i=0;i<N;++i)
        for(uint j=0;j<N;++j) acc[i][j]=simdgroup_float8x8(0.f);
    for(uint t=0;t<k;t+=8){
        simdgroup_float8x8 x[N], y[N];
        #pragma clang loop unroll(full)
        for(uint i=0;i<N;++i){
            ulong pos=ulong(row+8*i+r)*k+t+c;
            x[i].thread_elements()[0]=as_type<float>(uint(a[pos])<<16);
            x[i].thread_elements()[1]=as_type<float>(uint(a[pos+1])<<16);
            if(p[5]) simdgroup_load(y[i], b+ulong(col+8*i)*k+t,k,ulong2(0),true);
            else simdgroup_load(y[i], b+ulong(t)*m+col+8*i,m);
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<N;++i)
            #pragma clang loop unroll(full)
            for(uint j=0;j<N;++j)
                simdgroup_multiply_accumulate(acc[i][j],x[i],y[j],acc[i][j]);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<N;++i)
        #pragma clang loop unroll(full)
        for(uint j=0;j<N;++j)
            for(uint q=0;q<2;++q){
                uint dest=col+8*j+c+q;
                if(dest>=start) out[ulong(row+8*i+r)*m+dest]=acc[i][j].thread_elements()[q];
            }
}
template [[host_name("packed_small")]] kernel void packed_product<2>(device const ushort *, device const float *, device float *, constant ulong *, uint);
template [[host_name("packed_wide")]] kernel void packed_product<4>(device const ushort *, device const float *, device float *, constant ulong *, uint);
