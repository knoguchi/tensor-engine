#include <metal_stdlib>
using namespace metal;

// Scalar kernels use 32 threads per group. Metadata starts with triples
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

// Gather only the last row per request for the final FFN and output norm.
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

// A page keeps the 16 keys of one head adjacent, followed by the
// corresponding values. The layer offset in p[2] is measured in tokens.
inline uint key_row(device const uint *meta, uint row, uint pos, uint head, uint heads, uint base) {
    uint page=base/16+meta[meta[3*row+2]+pos/16];
    return (page*heads+head)*32+pos%16;
}

inline float2 rope_pair(float2 v, uint pos, uint pair, float base) {
    float theta=float(pos)*pow(base,-float(pair)/32.0f);
    float2 a=float2(cos(theta),sin(theta));
    return v.x*a+v.y*float2(-a.y,a.x);
}

kernel void rotate_store(device float2 *q, device const float2 *k, device const float2 *v,
                         device float2 *kv, device const uint *meta, PARAM, SIMD) {
    uint row=g/p[0], h=g%p[0], pos=meta[3*row+1];
    uint j=g*32+lane;
    q[j]=rope_pair(q[j],pos,lane,as_type<float>(p[3]));
    if(h<p[1]) {
        uint src=(row*p[1]+h)*32+lane;
        uint dst=key_row(meta,row,pos,h,p[1],p[2])*32+lane;
        kv[dst]=rope_pair(k[src],pos,lane,as_type<float>(p[3]));
        kv[dst+16*32]=v[src];
    }
}

kernel void attend(device const float2 *q, device const float2 *kv, device const uint *meta,
                   device float2 *y, PARAM, SIMD) {
    // A single-token step partitions the prefix across at most 64 groups
    // per head. Mixed batches keep independent, unpartitioned row scans.
    uint parts=p[4], query_id=g/parts, row=query_id/p[0];
    uint h=(query_id%p[0])/(p[0]/p[1]);
    float2 query=q[query_id*32+lane], acc=0;
    float peak=-INFINITY, denom=0;
    uint len=meta[3*row+1]+1, part=g%parts;
    uint start=(len/parts)*part+min(part,len%parts);
    uint end=start+len/parts+uint(part<len%parts);
    for(uint t=start;t<end;++t) {
        uint j=key_row(meta,row,t,h,p[1],p[2])*32+lane;
        float score=simd_sum(dot(query,kv[j]))*as_type<float>(p[3]);
        float next=max(score,peak), a=exp(peak-next), b=exp(score-next);
        acc=a*acc+b*kv[j+16*32];
        denom=a*denom+b;
        peak=next;
    }
    if (parts==1) {
        y[g*32+lane]=acc/denom;
    } else {
        y[g*33+lane]=acc;
        if (lane==0) y[g*33+32]=float2(peak,denom);
    }
}

// Combine local softmax numerators and denominators at a common maximum.
kernel void merge_attention(device const float2 *partials, device float2 *y, PARAM, SIMD) {
    uint parts=p[0], base=g*parts*33;
    float peak=-INFINITY;
    for (uint i=lane;i<parts;i+=32)
        peak=max(peak,partials[base+i*33+32].x);
    peak=simd_max(peak);
    threadgroup float weights[64];
    float denom=0;
    for (uint i=lane;i<parts;i+=32) {
        float2 state=partials[base+i*33+32];
        weights[i]=exp(state.x-peak);
        denom+=state.y*weights[i];
    }
    denom=simd_sum(denom);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float2 sum=0;
    for (uint i=0;i<parts;++i) sum+=weights[i]*partials[base+i*33+lane];
    y[g*32+lane]=sum/denom;
}

kernel void route(device const float *x, device const float4 *w, device uint *ids,
                  device float *prob, PARAM, SIMD, uint sg [[simdgroup_index_in_threadgroup]]) {
    // Eight groups each produce four router logits. Only the first group
    // selects the top-k and normalizes the chosen logits.
    threadgroup float logits[32];
    float4 dot4=0;
    for (uint i=lane;i<p[0];i+=32) dot4+=x[g*p[0]+i]*w[i*8+sg];
    dot4=simd_sum(dot4);
    if (lane==0) for (uint i=0;i<4;++i) logits[4*sg+i]=dot4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg!=0) return;
    float s=logits[lane];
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

kernel void residual(device float *x, device const float *y, device const float *prob,
                     device const uint *meta, PARAM, MAP) {
    float sum=0;
    for(uint j=0;j<p[1];++j) {
        uint r=(i/p[0])*p[1]+j;
        sum+=y[r*p[0]+i%p[0]]*(p[3] ? prob[r] : 1.0f);
    }
    uint dst=p[4] ? meta[3*p[4]+i/p[0]]*p[0]+i%p[0] : i;
    x[dst]+=as_type<float>(p[2])*sum;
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

// A route is the flattened (token, top-k slot) index. Build the permutation
// and the nonempty tiles once per layer for all three expert projections.
// Only the first SIMD group computes the two exclusive prefix sums.
kernel void expert_tiles(device const uint *ids, device uint *order, device uint4 *tiles,
                         PARAM, uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[32];
    if (tid < 32) atomic_store_explicit(&counts[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid; i<p[0]; i+=128)
        atomic_fetch_add_explicit(&counts[ids[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        uint rows=atomic_load_explicit(&counts[tid], memory_order_relaxed);
        uint first=simd_prefix_exclusive_sum(rows);
        uint blocks=(rows+63)/64;
        uint start=simd_prefix_exclusive_sum(blocks);
        uint total=simd_sum(blocks);
        for (uint j=0; j<blocks; ++j)
            tiles[start+j]=uint4(tid,first+j*64,min(64u,rows-j*64),total);
        atomic_store_explicit(&counts[tid], first, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid; i<p[0]; i+=128) {
        uint slot=atomic_fetch_add_explicit(&counts[ids[i]], 1, memory_order_relaxed);
        order[slot]=i;
    }
}

// Four SIMD groups each accumulate a 32x32 quadrant. One K panel spans
// exactly one Q8_0 block per output column. Share the decoded panel and
// activations across quadrants, retaining Float32 inputs and accumulators.
// For GLU, the two 16-column halves hold gate and up for the same
// output channels. The input panel is loaded once for both projections.
template<bool glu>
inline void multiply_tile(device const float *x, device const char *w,
                          uint k, uint size, uint src, uint base, uint valid,
                          uint tid, uint sg, threadgroup float *left, threadgroup float *right,
                          thread simdgroup_float8x8 (&acc)[4][4]) {
    uint r=sg/2*32, c=sg%2*32;
    uint row=tid/2, j=tid%2*16;
    #pragma clang loop unroll(full)
    for (uint a=0;a<4;++a)
        #pragma clang loop unroll(full)
        for (uint b=0;b<4;++b) acc[a][b]=simdgroup_float8x8(0.0f);

    // Store each 8x8 fragment contiguously. Both threads covering a row
    // contribute two fragments each, in the same order as the K loop.
    uint slot=(row/8)*256+(row%8)*8;
    for (uint panel=0;panel<k;panel+=32) {
        float scale=scale_at(w,size,base+panel);

        #pragma clang loop unroll(full)
        for (uint t=j;t<j+16;t+=4) {
            float4 values=*reinterpret_cast<device const float4 *>(x+src+panel+t);
            char4 codes=*reinterpret_cast<device const char4 *>(w+base+panel+t);
            *reinterpret_cast<threadgroup float4 *>(left+slot+(t/8)*64+(t%8))=values;
            *reinterpret_cast<threadgroup float4 *>(right+slot+(t/8)*64+(t%8))=float4(codes)*scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Empty quadrants still help stage the panel and join both barriers.
        if (r<valid) {
            #pragma clang loop unroll(full)
            for (uint t=0;t<32;t+=8) {
                simdgroup_float8x8 a[4], b[4];
                #pragma clang loop unroll(full)
                for (uint i=0;i<4;++i) {
                    simdgroup_load(a[i],left+(r+8*i)*32+t*8,8);
                }
                #pragma clang loop unroll(full)
                for (uint i=0;i<4;++i) {
                    uint channel=glu ? c/2+(i%2)*8+(i/2)*32 : c+8*i;
                    simdgroup_load(b[i],right+channel*32+t*8,8,ulong2(0),true);
                }
                #pragma clang loop unroll(full)
                for (uint i=0;i<4;++i)
                    #pragma clang loop unroll(full)
                    for (uint l=0;l<4;++l)
                        simdgroup_multiply_accumulate(acc[i][l],a[i],b[l],acc[i][l]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<bool glu>
inline void project(device const float *x, device const char *w, device float *y,
                    device const uint *order, device const uint4 *tiles, device const char *up,
                    constant uint *p, uint g, uint tid, uint sg,
                    threadgroup float *left, threadgroup float *right) {
    constexpr uint cols=glu ? 32 : 64;
    uint k=p[0], n=p[1], blocks=(n+cols-1)/cols, tile=g/blocks, col=g%blocks*cols;
    // A 32-column tail duplicates the valid weight panel and skips its store.
    uint width=min(cols,n-col);
    if (tile>=tiles[0].w) return;
    uint4 desc=tiles[tile];

    uint row=tid/2;
    // Keep intermediate GLU rows in expert order. Down reads them
    // sequentially and scatters to the original token/route exactly once.
    uint route=0;
    if (row<desc.z) route=glu ? order[desc.y+row] : desc.y+row;
    uint src=(glu ? route/p[4] : route)*k;
    uint base=(desc.x*n+col+(row%width))*k;
    uint r=sg/2*32;
    simdgroup_float8x8 acc[4][4];
    multiply_tile<glu>(x,glu && row>=32 ? up : w,k,p[2],src,base,desc.z,tid,sg,left,right,acc);
    // Apple 8x8 fragment layout, also used by flash_prefill below.
    uint lane=tid%32;
    uint localRow=((lane>>1)&3) | ((lane>>2)&4);
    uint pair=((lane&1)<<1) | ((lane&8)>>1);
    #pragma clang loop unroll(full)
    for (uint a=0;a<4;++a) {
        uint m=r+8*a+localRow;
        if (m>=desc.z) continue;
        uint dst=glu ? desc.y+m : order[desc.y+m];
        #pragma clang loop unroll(full)
        for (uint b=0;b<cols/16;++b) {
            uint column=(sg%2)*(cols/2)+8*b+pair;
            if (column>=width) continue;
            float2 val=float2(acc[a][b].thread_elements()[0],acc[a][b].thread_elements()[1]);
            if (glu) {
                float2 other=float2(acc[a][b+2].thread_elements()[0],acc[a][b+2].thread_elements()[1]);
                val=val/(1.0f+exp(-val))*other;
            }
            *reinterpret_cast<device float2 *>(y+dst*n+col+column)=val;
        }
    }
}

kernel void tiled_mm(device const float *x, device const char *w, device float *y,
                      device const uint *order, device const uint4 *tiles,
                      PARAM, uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float left[64*32], right[64*32];
    project<false>(x,w,y,order,tiles,w,p,g,tid,sg,left,right);
}

kernel void expert_glu(device const float *x, device const char *w, device float *y,
                      device const uint *order, device const uint4 *tiles,
                      device const char *up,
                      PARAM, uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float left[64*32], right[64*32];
    project<true>(x,w,y,order,tiles,up,p,g,tid,sg,left,right);
}

// Dense blocks each project one head for up to 64 rows. The final layer
// can start at the last row for Q and output while K/V cover the prefix.
template<bool qkv>
inline void dense_tile(device const float *x, device const char *w, device float2 *y,
                       device const uint *meta, constant uint *p, uint first, uint head,
                       uint kind, uint tid, uint sg, threadgroup float *left, threadgroup float *right) {
    uint k=p[0], rows=p[1], kv_heads=p[2];
    uint valid=min(64u,rows-first), r=sg/2*32, c=sg%2*32;
    uint row=tid/2, size=(kind==0 ? k : kv_heads*64)*k;
    uint base=(head*64+row)*k;
    uint src=(first+min(valid-1,row))*k;
    simdgroup_float8x8 acc[4][4];
    multiply_tile<false>(x,w,k,size,src,base,valid,tid,sg,left,right,acc);
    uint lane=tid%32, rr=((lane>>1)&3) | ((lane>>2)&4);
    uint pair=c/2+(lane&1)+((lane&8)>>2);
    #pragma clang loop unroll(full)
    for (uint i=0;i<4;++i) {
        uint m=first+r+i*8+rr;
        if (m>=rows) continue;
        uint dst=(m*k+head*64)/2;
        if (qkv && kind!=0) {
            uint key=key_row(meta,m,meta[3*m+1],head,kv_heads,p[3]);
            dst=(key+(kind-1)*16)*32;
        }
        #pragma clang loop unroll(full)
        for (uint l=0;l<4;++l) {
            float2 v=float2(acc[i][l].thread_elements()[0],acc[i][l].thread_elements()[1]);
            uint j=pair+4*l;
            if (qkv) {
                if (kind!=2) v=rope_pair(v,meta[3*m+1],j,as_type<float>(p[4]));
                y[dst+j]=v;
            } else {
                y[dst+j]+=v*as_type<float>(p[4]);
            }
        }
    }
}

kernel void dense_qkv(device const float *x, device const char *wq, device const char *wk,
                      device const char *wv, device float2 *q, device float2 *kv,
                      device const uint *meta, PARAM, uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float left[64*32], right[64*32];
    uint heads=p[0]/64, query_tiles=((p[1]-p[5]+63)/64)*heads;
    bool query=g<query_tiles;
    uint part=query ? g : g-query_tiles;
    uint first=query ? p[5]+part/heads*64 : part/(2*p[2])*64;
    uint kind=query ? 0 : 1+(part/p[2])%2;
    dense_tile<true>(x,query ? wq : (kind==1 ? wk : wv),query ? q : kv,meta,p,first,
                     part%(query ? heads : p[2]),kind,tid,sg,left,right);
}

kernel void dense_residual(device const float *x, device const char *w, device float2 *y,
                           PARAM, uint g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float left[64*32], right[64*32];
    uint heads=p[0]/64;
    dense_tile<false>(x,w,y,nullptr,p,p[5]+g/heads*64,g%heads,0,tid,sg,left,right);
}

// One SIMD group evaluates eight consecutive queries of one head. On Apple
// GPUs an 8x8 fragment gives each lane a horizontal pair. Lane bits 0 and 3
// select the column pair and the other three bits select the row.
kernel void flash_prefill(device const float2 *q, device const float *kv,
                          device const uint *meta, device float2 *y, PARAM, SIMD) {
    uint head=g%p[0], first=p[5]+(g/p[0])*8;
    uint r=((lane>>1)&3) | ((lane>>2)&4);
    uint c=((lane&1)<<1) | ((lane&8)>>1);
    uint row=min(first+r,p[4]-1), pos=meta[3*row+1];
    uint last=meta[3*min(first+7,p[4]-1)+1];
    constexpr uint stride=64;
    uint h=head/(p[0]/p[1]);
    uint offset=(row*p[0]+head)*32+c/2;
    // Unroll fixed fragment indices to avoid dynamically indexed private
    // arrays. The variable-length page loop stays rolled.
    simdgroup_float8x8 query[8], sum[8];
    #pragma clang loop unroll(full)
    for (uint d=0;d<8;++d) {
        float2 pair=q[offset+d*4];
        query[d].thread_elements()[0]=pair.x;
        query[d].thread_elements()[1]=pair.y;
        sum[d]=simdgroup_float8x8(0.0f);
    }
    float peak=-INFINITY, denom=0;
    // Each key tile is exactly one physical KV page. Carry the online
    // softmax state across arbitrary page order without materializing scores.
    for (uint t=0;t<=last;t+=16) {
        uint base=key_row(meta,first,t,h,p[1],p[2])*64;
        simdgroup_float8x8 scores[2];
        float next=peak;
        #pragma clang loop unroll(full)
        for (uint j=0;j<2;++j) {
            scores[j]=simdgroup_float8x8(0.0f);
            #pragma clang loop unroll(full)
            for (uint d=0;d<8;++d) {
                simdgroup_float8x8 key;
                simdgroup_load(key,kv+base+j*8*stride+d*8,stride,ulong2(0),true);
                simdgroup_multiply_accumulate(scores[j],query[d],key,scores[j]);
            }
            #pragma clang loop unroll(full)
            for (uint i=0;i<2;++i) {
                float s=t+j*8+c+i<=pos ? scores[j].thread_elements()[i]*as_type<float>(p[3]) : -INFINITY;
                scores[j].thread_elements()[i]=s;
                next=max(next,s);
            }
        }
        next=max(next,simd_shuffle_xor(next,1));
        next=max(next,simd_shuffle_xor(next,8));
        float rescale=exp(peak-next), mass=0;
        #pragma clang loop unroll(full)
        for (uint j=0;j<2;++j) {
            #pragma clang loop unroll(full)
            for (uint i=0;i<2;++i) {
                float prob=exp(scores[j].thread_elements()[i]-next);
                scores[j].thread_elements()[i]=prob;
                mass+=prob;
            }
        }
        mass+=simd_shuffle_xor(mass,1);
        mass+=simd_shuffle_xor(mass,8);
        denom=denom*rescale+mass;
        peak=next;
        #pragma clang loop unroll(full)
        for (uint d=0;d<8;++d) {
            sum[d].thread_elements()[0]*=rescale;
            sum[d].thread_elements()[1]*=rescale;
            #pragma clang loop unroll(full)
            for (uint j=0;j<2;++j) {
                simdgroup_float8x8 value;
                simdgroup_load(value,kv+base+16*64+j*8*stride+d*8,stride);
                // A recycled page can contain stale values beyond the prefix.
                if (t+j*8+r>last) {
                    value.thread_elements()[0]=0;
                    value.thread_elements()[1]=0;
                }
                simdgroup_multiply_accumulate(sum[d],scores[j],value,sum[d]);
            }
        }
    }
    if (first+r<p[4]) {
        #pragma clang loop unroll(full)
        for (uint d=0;d<8;++d)
            y[offset+d*4]=float2(sum[d].thread_elements()[0],sum[d].thread_elements()[1])/denom;
    }
}
