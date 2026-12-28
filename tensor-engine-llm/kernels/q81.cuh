// Q8_1 scratch: each row holds K signed bytes followed by K/32 pairs
// of binary16 (scale, sum). Symmetric Q8_0 weights only need the scale.
__device__ __forceinline__ float activation_scale(const signed char *x, unsigned k, unsigned i) {
    const unsigned short h = reinterpret_cast<const unsigned short *>(x+k)[2*(i/32)];
    float s;
    asm("cvt.f32.f16 %0, %1;" : "=f"(s) : "h"(h));
    return s;
}

__device__ __forceinline__ void pack_warp(float v, signed char *row, unsigned j, unsigned k) {
    float amax = fabsf(v);
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff,amax,d));
    }
    const float scale = amax / 127.f;
    const int code = scale > 0.f ? (int)roundf(v/scale) : 0;
    row[j] = code;
    int sum = code;
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff,sum,d);
    if (!(j%32)) reinterpret_cast<unsigned *>(row+k)[j/32] = half_pair(scale,scale*sum);
}

extern "C" __global__ void quantize_q81(const float *input, signed char *out,
                                        unsigned count, unsigned k) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return; // complete warps only
    const float v = input[i];
    const unsigned j = i%k;
    signed char *row = out + (size_t)(i/k)*(k/32*36);
    pack_warp(v,row,j,k);
}

// The F32 output also feeds the router. Reuse the normalized values in
// registers for the packed projections without a second kernel launch.
extern "C" __global__ void rms_q81(const float *x, const float *weight, float *out,
                                   unsigned width, float epsilon, signed char *packed) {
    const float factor = rms_factor(x,width,epsilon);
    const size_t offset = (size_t)blockIdx.x * width;
    signed char *row = packed + (size_t)blockIdx.x*(width/32*36);
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = x[offset+j] * factor * weight[j];
        out[offset+j] = v;
        pack_warp(v,row,j,width);
    }
}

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
    if (!threadIdx.x) out[(size_t)pair*n+col] = g * (1.f/(1.f+expf(-g))) * u;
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

// Like ggml CUDA's mmid, build a compact per-expert row list and a
// bounded set of tile descriptors. Gate, up and down share this map.
// Each 1024-route chunk has 32 full tiles plus one seam per expert.
struct Q81Tile {
    unsigned expert, count, rows[32];
};
static_assert(sizeof(Q81Tile) == 34*sizeof(unsigned));

extern "C" __global__ void q81_routes(unsigned *ids, unsigned pairs) {
    const unsigned expert = blockIdx.y;
    const unsigned tid = threadIdx.y*32 + threadIdx.x;
    const unsigned base = blockIdx.z*1024;
    __shared__ unsigned rows[1024], masks[32], prefix[4];
    unsigned lower = 0;
    for (unsigned i = base+tid; i < min(pairs,base+1024); i += 128)
        lower += ids[i] < expert;
    #pragma unroll
    for (int d = 16; d; d >>= 1) lower += __shfl_down_sync(0xffffffff,lower,d);
    if (!threadIdx.x) prefix[threadIdx.y] = lower;
    __syncthreads();
    lower = prefix[0]+prefix[1]+prefix[2]+prefix[3];
    const unsigned count = route_rows(reinterpret_cast<const float *>(ids),pairs,rows,masks);
    Q81Tile *tiles = reinterpret_cast<Q81Tile *>(ids+pairs) + blockIdx.z*(32+gridDim.y);
    const unsigned start = lower/32 + expert;
    // Adjacent experts own disjoint ranges. Clear unused slots on every layer.
    const unsigned end = expert+1 == gridDim.y ? 32+gridDim.y : (lower+count)/32+expert+1;
    if (start+tid < end) {
        tiles[start+tid].expert = expert;
        tiles[start+tid].count = min(32u, count-min(count,tid*32));
    }
    for (unsigned i = tid; i < count; i += 128)
        tiles[start+i/32].rows[i%32] = rows[i];
}

extern "C" __global__ void q81_matrix(const signed char *x, const signed char *w,
                                      const unsigned *ids, float *out, unsigned pairs,
                                      unsigned divisor, unsigned k, unsigned n) {
    const unsigned warp = threadIdx.y;
    if (!ids) {
        q81_product<2>(x,w,out,nullptr,blockIdx.z*32 + warp/2*16,pairs,
                       blockIdx.x*32 + warp%2*16,1,k,n,0,1);
        return;
    }
    const Q81Tile &tile = reinterpret_cast<const Q81Tile *>(ids+pairs)[blockIdx.z*gridDim.y+blockIdx.y];
    const unsigned first = warp/2*16;
    if (first < tile.count)
        q81_product<4>(x,w,out,tile.rows,first,tile.count,blockIdx.x*64+warp%2*32,
                       divisor,k,n,tile.expert,gridDim.y-32);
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
