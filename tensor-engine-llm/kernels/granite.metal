#include <metal_stdlib>
using namespace metal;

// Each dispatch uses 32 threads per group. Metadata starts with triples
// (token, absolute position, page table offset), then last rows and tables.
#define PARAM constant uint *p [[buffer(8)]]
#define SIMD uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
#define MAP uint i [[thread_position_in_grid]]

inline float scale_at(device const char *w, uint size, uint i) {
    return float(reinterpret_cast<device const half *>(w + size)[i / 32]);
}

kernel void embed(device const char *w, device const uint *meta, device float *x, PARAM, MAP) {
    uint j = meta[3*(i/p[0])]*p[0] + i%p[0];
    x[i] = float(w[j])*scale_at(w,p[1],j)*as_type<float>(p[2]);
}

// Gather the last row of each request only for the final normalization.
kernel void rms(device const float *x, device const float *w, device float *y,
                device const uint *meta, PARAM, SIMD) {
    uint e=p[0], row=p[2] ? meta[3*p[2]+g] : g;
    float sum=0;
    for(uint i=lane;i<e;i+=32) sum+=x[row*e+i]*x[row*e+i];
    float inv=rsqrt(simd_sum(sum)/float(e)+as_type<float>(p[1]));
    for(uint i=lane;i<e;i+=32) y[g*e+i]=x[row*e+i]*inv*w[i];
}

// One SIMD group per dot product. Mode 0 is dense, 1 broadcasts the
// normalized row to selected experts, 2 consumes their distinct hidden rows.
kernel void product(device const float *x, device const char *w, device float *y,
                    device const uint *ids, PARAM, SIMD) {
    uint k=p[0], n=p[1], row=g/n;
    uint expert=p[3] ? ids[row] : 0;
    uint base=(expert*n+g%n)*k;
    uint src=(p[3]==1 ? row/p[4] : row)*k;
    float sum=0;
    for(uint j=4*lane;j<k;j+=128) {
        float4 a=*reinterpret_cast<device const float4 *>(x+src+j);
        float4 b=float4(*reinterpret_cast<device const char4 *>(w+base+j));
        sum+=dot(a,b)*scale_at(w,p[2],base+j);
    }
    float result=simd_sum(sum);
    if(lane==0) y[g]=result;
}

inline uint location(device const uint *meta, uint row, uint pos) {
    return 16*meta[meta[3*row+2]+pos/16]+pos%16;
}

// KV is [layer, physical token, key/value, kv head, 32 pairs].
kernel void rotate_store(device float2 *q, device const float2 *k, device const float2 *v,
                         device float2 *kv, device const uint *meta, PARAM, SIMD) {
    uint row=g/p[0], h=g%p[0], pos=meta[3*row+1];
    float angle=float(pos)*pow(as_type<float>(p[3]),-float(lane)/32.0f);
    float2 a=float2(cos(angle),sin(angle));
    uint j=g*32+lane;
    q[j]=q[j].x*a+q[j].y*float2(-a.y,a.x);
    if(h<p[1]) {
        uint src=(row*p[1]+h)*32+lane;
        uint dst=((p[2]+location(meta,row,pos))*2*p[1]+h)*32+lane;
        kv[dst]=k[src].x*a+k[src].y*float2(-a.y,a.x);
        kv[dst+p[1]*32]=v[src];
    }
}

kernel void attend(device const float2 *q, device const float2 *kv, device const uint *meta,
                   device float2 *y, PARAM, SIMD) {
    uint row=g/p[0], h=(g%p[0])/(p[0]/p[1]);
    float2 query=q[g*32+lane], acc=0;
    float peak=-INFINITY, denom=0;
    for(uint t=0;t<=meta[3*row+1];++t) {
        uint j=((p[2]+location(meta,row,t))*2*p[1]+h)*32+lane;
        float score=simd_sum(dot(query,kv[j]))*as_type<float>(p[3]);
        float next=max(score,peak), a=exp(peak-next), b=exp(score-next);
        acc=a*acc+b*kv[j+p[1]*32];
        denom=a*denom+b;
        peak=next;
    }
    y[g*32+lane]=acc/denom;
}

kernel void route(device const float *x, device const float *w, device uint *ids,
                  device float *prob, PARAM, SIMD) {
    float s=0;
    for(uint i=0;i<p[0];++i) s+=x[g*p[0]+i]*w[i*32+lane];
    float peak=simd_max(s), total=0, value=0;
    for(uint i=0;i<p[1];++i) {
        float best=simd_max(s);
        uint id=simd_min(s==best ? lane : 32u);
        if(i==lane) { ids[g*p[1]+i]=min(id,31u); value=exp(best-peak); }
        total+=exp(best-peak);
        if(lane==id) s=-INFINITY;
    }
    if(lane<p[1]) prob[g*p[1]+lane]=value/total;
}

kernel void glu(device float *gate, device const float *up, MAP) {
    gate[i]=gate[i]/(1.0f+exp(-gate[i]))*up[i];
}

kernel void residual(device float *x, device const float *y, device const float *prob, PARAM, MAP) {
    float sum=0;
    for(uint j=0;j<p[1];++j) {
        uint r=(i/p[0])*p[1]+j;
        sum+=y[r*p[0]+i%p[0]]*(p[3] ? prob[r] : 1.0f);
    }
    x[i]+=as_type<float>(p[2])*sum;
}

kernel void greedy(device const float *scores, device uint *out, PARAM, SIMD) {
    float best=-INFINITY;
    uint id=0;
    for(uint i=lane;i<p[0];i+=32) {
        float s=scores[g*p[0]+i];
        if(s>best) { best=s; id=i; }
    }
    float peak=simd_max(best);
    uint winner=simd_min(best==peak ? id : UINT_MAX);
    if(lane==0) out[g]=winner;
}
