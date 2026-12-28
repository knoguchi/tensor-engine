__device__ __forceinline__ float q81_dot(const signed char *x, const signed char *w,
                                         size_t size, size_t start, unsigned k) {
    float sum = 0.f;
    if (k%128 == 0) {
        #pragma unroll 2
        for (unsigned i = threadIdx.x*16; i < k; i += 512) {
            const int4 a = *reinterpret_cast<const int4 *>(x+i);
            const int4 b = *reinterpret_cast<const int4 *>(w+start+i);
            int dot = __dp4a(a.y,b.y,__dp4a(a.x,b.x,0));
            dot = __dp4a(a.w,b.w,__dp4a(a.z,b.z,dot));
            sum = fmaf(float(dot), activation_scale(x,k,i)*q8_scale(w,size,start+i),sum);
        }
    } else {
        for (unsigned i = threadIdx.x*8; i < k; i += 256) {
            const int2 a = *reinterpret_cast<const int2 *>(x+i);
            const int2 b = *reinterpret_cast<const int2 *>(w+start+i);
            const int dot = __dp4a(a.y,b.y,__dp4a(a.x,b.x,0));
            sum = fmaf(float(dot), activation_scale(x,k,i)*q8_scale(w,size,start+i),sum);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff,sum,d);
    return sum;
}

extern "C" __global__ void q81_vector(const signed char *x, const signed char *w,
                                      float *out, unsigned k, unsigned n) {
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (col >= n) return;
    const float v = q81_dot(x,w,(size_t)n*k,(size_t)col*k,k);
    if (!threadIdx.x) out[col] = v;
}

extern "C" __global__ void q81_selected(const signed char *x, const signed char *w,
                                        const float *ids, float *out, unsigned experts,
                                        unsigned divisor, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (expert >= experts || col >= n) return;
    const float v = q81_dot(x+(size_t)(pair/divisor)*(k/32*36),w,(size_t)experts*n*k,
                            ((size_t)expert*n+col)*k,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = v;
}

extern "C" __global__ void q81_gate_up(const signed char *x, const signed char *gate,
                                       const signed char *up, const float *ids, float *out,
                                       unsigned experts, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (expert >= experts || col >= n) return;
    const size_t start = ((size_t)expert*n+col)*k, size = (size_t)experts*n*k;
    const float g = q81_dot(x,gate,size,start,k);
    const float u = q81_dot(x,up,size,start,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = swiglu(g,u);
}

// One warp owns 16 rows. Two signed m8n8k16 instructions per 8x8
// fragment cover a complete 32-value block even on SM 75.
template<unsigned strips, unsigned blocks>
__device__ __forceinline__ void q81_tile(
    const signed char *x, const signed char *w, float *out, const unsigned *rows,
    unsigned first, unsigned count, unsigned col, unsigned divisor,
    unsigned k, unsigned n, unsigned expert, unsigned experts) {
    const unsigned lane = threadIdx.x, group = lane/4, pair = lane%4*2;
    const unsigned row = first + group;
    unsigned dst[2];
    const signed char *src[2];
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = row + 8*i;
        dst[i] = r < count ? (rows ? rows[r] : r) : 0;
        src[i] = x + (size_t)(dst[i]/divisor)*(k/32*36);
    }
    const size_t size = (size_t)experts*n*k;
    const size_t offset = ((size_t)expert*n + col)*k;
    float sum[strips][4] = {};
    // When K is divisible by 128 both sets of scales are vector aligned.
    // Otherwise process one 32-value block at a time.
    for (unsigned start = 0; start < k; start += blocks*32) {
        uint2 swb[strips][2];
        uint4 sx[2];
        if (blocks == 4) {
            #pragma unroll
            for (unsigned j = 0; j < strips; ++j) {
                #pragma unroll
                for (unsigned c = 0; c < 2; ++c) {
                    const size_t p = (offset+(j*8+pair+c)*k+start)/32;
                    swb[j][c] = *reinterpret_cast<const uint2 *>(w+size+2*p);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i)
                sx[i] = *reinterpret_cast<const uint4 *>(src[i]+k+start/8);
        }
        #pragma unroll
        for (unsigned t = 0; t < blocks; ++t) {
            const unsigned base = start+t*32;
            int dot[strips][4] = {};
            #pragma unroll
            for (unsigned z = 0; z < 32; z += 16) {
                const unsigned p = base + z + pair*2;
                int a[2];
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i)
                    a[i] = *reinterpret_cast<const int *>(src[i]+p);
                #pragma unroll
                for (unsigned j = 0; j < strips; ++j) {
                    const int b = *reinterpret_cast<const int *>(w+offset+(j*8+group)*k+p);
                    #pragma unroll
                    for (unsigned i = 0; i < 2; ++i)
                        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                            "{%0,%1}, {%2}, {%3}, {%0,%1};"
                            : "+r"(dot[j][2*i]), "+r"(dot[j][2*i+1])
                            : "r"(a[i]), "r"(b));
                }
            }
            #pragma unroll
            for (unsigned j = 0; j < strips; ++j) {
                #pragma unroll
                for (unsigned c = 0; c < 2; ++c) {
                    float sw;
                    if (blocks == 4) {
                        const uint2 v = swb[j][c];
                        const unsigned short h = (t < 2 ? v.x : v.y) >> (16*(t%2));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(sw) : "h"(h));
                    } else {
                        sw = q8_scale(w,size,offset+(j*8+pair+c)*k+base);
                    }
                    #pragma unroll
                    for (unsigned i = 0; i < 2; ++i) {
                        float scale;
                        if (blocks == 4) {
                            const uint4 v = sx[i];
                            const unsigned short h = t == 0 ? v.x : t == 1 ? v.y : t == 2 ? v.z : v.w;
                            asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(h));
                        } else {
                            scale = activation_scale(src[i],k,base);
                        }
                        sum[j][2*i+c] = fmaf(float(dot[j][2*i+c]),sw*scale,sum[j][2*i+c]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (row + i*8 >= count) continue;
        #pragma unroll
        for (unsigned j = 0; j < strips; ++j) {
            float *p = out + (size_t)dst[i]*n + col + j*8 + pair;
            *reinterpret_cast<float2 *>(p) = make_float2(sum[j][2*i], sum[j][2*i+1]);
        }
    }
}
template<unsigned strips>
__device__ __forceinline__ void q81_product(
    const signed char *x, const signed char *w, float *out, const unsigned *rows,
    unsigned first, unsigned count, unsigned col, unsigned divisor,
    unsigned k, unsigned n, unsigned expert, unsigned experts) {
    if (k%128 == 0)
        q81_tile<strips,4>(x,w,out,rows,first,count,col,divisor,k,n,expert,experts);
    else
        q81_tile<strips,1>(x,w,out,rows,first,count,col,divisor,k,n,expert,experts);
}

extern "C" __global__ void q81_matrix(const signed char *x, const signed char *w,
                                      const unsigned *ids, float *out, unsigned pairs,
                                      unsigned divisor, unsigned k, unsigned n) {
    const unsigned warp = threadIdx.y;
    q81_product<2>(x,w,out,nullptr,blockIdx.z*32 + warp/2*16,pairs,
                   blockIdx.x*32 + warp%2*16,1,k,n,0,1);
}

// Decode's small K and V projections share the Q launch and input row.
extern "C" __global__ void q81_qkv(const signed char *x, const signed char *wq,
                                   const signed char *wk, const signed char *wv,
                                   float *q, float *k, float *v, unsigned e, unsigned stride) {
    const unsigned id = blockIdx.x*blockDim.y + threadIdx.y;
    const bool query = id < e, key = id < e+stride;
    const unsigned col = query ? id : key ? id-e : id-e-stride;
    const signed char *w = query ? wq : key ? wk : wv;
    float *out = query ? q : key ? k : v;
    const float value = q81_dot(x,w,(size_t)(query ? e : stride)*e,(size_t)col*e,e);
    if (!threadIdx.x) out[col] = value;
}
