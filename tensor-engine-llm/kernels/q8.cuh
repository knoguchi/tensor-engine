// Each tensor stores its GGUF signed codes followed by the original binary16
// scales. A contiguous group of 32 codes shares one scale. No weight matrix
// is materialized in float storage.
__device__ __forceinline__ float q8_scale(const signed char *w, size_t size, size_t i) {
    const unsigned short h = reinterpret_cast<const unsigned short *>(w + size)[i / 32];
    float s;
    asm("cvt.f32.f16 %0, %1;" : "=f"(s) : "h"(h));
    return s;
}

extern "C" __global__ void q8_embed(const signed char *w, const unsigned *tokens,
                                    float *out, unsigned count, unsigned width,
                                    unsigned vocab, float factor) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = tokens[i/width];
    if (id >= vocab) return;
    const size_t j = (size_t)id * width + i%width;
    out[i] = w[j] * q8_scale(w, (size_t)vocab * width, j) * factor;
}

// One warp per output feature. Each lane reads four adjacent signed codes.
__device__ __forceinline__ float q8_dot(const float *x, const signed char *w,
                                        size_t size, size_t start, unsigned k) {
    const unsigned lane = threadIdx.x;
    float sum = 0.f;
    #pragma unroll 4
    for (unsigned i = lane*4; i < k; i += 128) {
        const char4 q = *reinterpret_cast<const char4 *>(w + start + i);
        const float4 a = *reinterpret_cast<const float4 *>(x + i);
        const float s = q8_scale(w,size,start+i);
        sum = fmaf(a.x,s*q.x,sum);
        sum = fmaf(a.y,s*q.y,sum);
        sum = fmaf(a.z,s*q.z,sum);
        sum = fmaf(a.w,s*q.w,sum);
    }
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff,sum,d);
    return sum;
}

extern "C" __global__ void q8_vector(const float *x, const signed char *w, float *out,
                                     unsigned k, unsigned n) {
    const unsigned col = blockIdx.x*8 + threadIdx.y;
    if (col >= n) return;
    const float v = q8_dot(x,w,(size_t)n*k,(size_t)col*k,k);
    if (!threadIdx.x) out[col] = v;
}

extern "C" __global__ void q8_selected(const float *x, const signed char *w,
                                       const float *ids, float *out, unsigned experts,
                                       unsigned divisor, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*8 + threadIdx.y;
    if (expert >= experts || col >= n) return;
    float v = q8_dot(x+(size_t)(pair/divisor)*k,w,(size_t)experts*n*k,
                     ((size_t)expert*n+col)*k,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = v;
}

extern "C" __global__ void q8_gate_up(const float *x, const signed char *gate,
                                      const signed char *up, const float *ids, float *out,
                                      unsigned experts, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*8 + threadIdx.y;
    if (expert >= experts || col >= n) return;
    const size_t start = ((size_t)expert*n+col)*k, size = (size_t)experts*n*k;
    const float g = q8_dot(x,gate,size,start,k);
    const float u = q8_dot(x,up,size,start,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = g * (1.f/(1.f+expf(-g))) * u;
}

// Router weights in the original GGUF are F32.
extern "C" __global__ void router_product(const float *x, const float *w, float *out,
                                          unsigned k, unsigned n) {
    const unsigned col = threadIdx.x;
    const unsigned row = blockIdx.x;
    float v = 0.f;
    if (col < n) {
        for (unsigned i = threadIdx.y; i < k; i += 8)
            v = fmaf(x[(size_t)row*k+i], w[(size_t)i*n+col], v);
    }
    __shared__ float sums[8][32];
    sums[threadIdx.y][col] = v;
    __syncthreads();
    if (threadIdx.y == 0 && col < n) {
        for (unsigned i = 1; i < 8; ++i) v += sums[i][col];
        out[(size_t)row*n+col] = v;
    }
}

// Dense and grouped products share a 32 x 64 output tile. The block
// unpacks only its current 32-feature strip in shared memory.
extern "C" __global__ void q8_matrix(const float *x, const signed char *w,
                                     const float *ids, float *out, unsigned pairs,
                                     unsigned divisor, unsigned k, unsigned n) {
    const unsigned lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
    const unsigned expert = blockIdx.y;
    __shared__ unsigned rows[1024], masks[32];
    __shared__ float a[32][32], b[64][33];
    unsigned count, tile, col0;
    if (ids) {
        count = route_rows(ids,pairs,rows,masks);
        tile = blockIdx.x%4*32;
        col0 = blockIdx.x/4*64;
    } else {
        count = pairs;
        tile = blockIdx.z*32;
        col0 = blockIdx.x*64;
    }
    for (unsigned first=tile; first<count; first+=128) {
        float sum[8][2] = {};
        const size_t size = (size_t)gridDim.y*n*k;
        const unsigned r = first + tid/8;
        const unsigned src = r<count ? (ids ? rows[r]/divisor : r) : 0;
        const unsigned c = (tid%8)*4;
        for (unsigned base=0; base<k; base+=32) {
            #pragma unroll
            for (unsigned p=0;p<2;++p) {
                const unsigned ar = tid/8+p*16;
                const unsigned row = first+ar;
                unsigned xr = p ? (row<count ? (ids ? rows[row]/divisor : row) : 0) : src;
                const float4 v = *reinterpret_cast<const float4 *>(x+(size_t)xr*k+base+c);
                a[ar][c]=v.x; a[ar][c+1]=v.y; a[ar][c+2]=v.z; a[ar][c+3]=v.w;
            }
            #pragma unroll
            for (unsigned p=0;p<4;++p) {
                const unsigned j = tid/8+p*16;
                if (col0+j<n) {
                    const size_t off = ((size_t)expert*n+col0+j)*k+base+c;
                    const char4 v = *reinterpret_cast<const char4 *>(w+off);
                    const float s = q8_scale(w,size,off);
                    b[j][c]=s*v.x; b[j][c+1]=s*v.y; b[j][c+2]=s*v.z; b[j][c+3]=s*v.w;
                }
            }
            __syncthreads();
            #pragma unroll
            for (unsigned z=0;z<32;++z) {
                #pragma unroll
                for (unsigned i=0;i<8;++i) {
                    const float v = a[warp+4*i][z];
                    sum[i][0]=fmaf(v,b[lane][z],sum[i][0]);
                    sum[i][1]=fmaf(v,b[lane+32][z],sum[i][1]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned i=0;i<8;++i) {
            unsigned row=first+warp+4*i;
            if (row<count) {
                const size_t dst=(size_t)(ids ? rows[row] : row)*n+col0+lane;
                if (col0+lane<n) out[dst]=sum[i][0];
                if (col0+lane+32<n) out[dst+32]=sum[i][1];
            }
        }
        if (!ids) break;
    }
}
