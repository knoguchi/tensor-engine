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
    if (!threadIdx.x) out[(size_t)pair*n+col] = swiglu(g,u);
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

// Each warp owns 16 rows. A group of four lanes handles a row of A
// and a column of B. One Q8 block spans four K=8 instructions. Apply
// its scale to the F32 partial sum, keeping the signed codes exact.
template<unsigned strips>
__device__ __forceinline__ void q8_tile(
    const float *x, const signed char *w, float *out, const unsigned *rows,
    unsigned first, unsigned count, unsigned col, unsigned divisor,
    unsigned k, unsigned n) {
    const unsigned lane = threadIdx.x, group = lane / 4, pair = lane % 4 * 2;
    const unsigned row = first + group;
    unsigned dst[2], src[2];
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = row + 8*i;
        dst[i] = r < count ? (rows ? rows[r] : r) : 0;
        src[i] = dst[i] / divisor;
    }
    const size_t size = (size_t)gridDim.y*n*k;
    const size_t offset = ((size_t)blockIdx.y*n + col)*k;
    float sum[strips][4] = {};
    for (unsigned base = 0; base < k; base += 32) {
        float dot[strips][4] = {};
        #pragma unroll
        for (unsigned z = 0; z < 32; z += 8) {
            unsigned a[2];
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const float2 v = *reinterpret_cast<const float2 *>(
                    x + (size_t)src[i]*k + base + z + pair);
                a[i] = half_pair(v.x, v.y);
            }
            #pragma unroll
            for (unsigned j = 0; j < strips; ++j) {
                const char2 q = *reinterpret_cast<const char2 *>(
                    w + offset + (j*8+group)*k + base + z + pair);
                const unsigned b = half_pair(q.x, q.y);
                asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(dot[j][0]), "+f"(dot[j][1]),
                      "+f"(dot[j][2]), "+f"(dot[j][3])
                    : "r"(a[0]), "r"(a[1]), "r"(b));
            }
        }
        #pragma unroll
        for (unsigned j = 0; j < strips; ++j) {
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const float s = q8_scale(w, size, offset + (j*8+pair+i)*k + base);
                sum[j][i] = fmaf(s, dot[j][i], sum[j][i]);
                sum[j][i+2] = fmaf(s, dot[j][i+2], sum[j][i+2]);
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

// Widths are multiples of 64. Dense projections use smaller tiles to
// expose more parallelism across a short prompt.
extern "C" __global__ void q8_matrix(const float *x, const signed char *w,
                                     const float *ids, float *out, unsigned pairs,
                                     unsigned divisor, unsigned k, unsigned n) {
    const unsigned warp = threadIdx.y;
    if (!ids) {
        q8_tile<2>(x,w,out,nullptr,blockIdx.z*32 + warp/2*16,pairs,
                   blockIdx.x*32 + warp%2*16,1,k,n);
        return;
    }
    __shared__ unsigned rows[1024], masks[32];
    const unsigned count = route_rows(ids,pairs,rows,masks);
    const unsigned col = blockIdx.x/4*64 + warp%2*32;
    for (unsigned first = blockIdx.x%4*32 + warp/2*16; first < count; first += 128)
        q8_tile<4>(x,w,out,rows,first,count,col,divisor,k,n);
}

// Decode only, k a multiple of 1024. Eight blocks compute the same
// interleaved FMA chains as router_product. Stage 128 rows in parallel
// so the warp consuming them in order does not wait on global loads.
extern "C" __global__ void router_partial(const float *x, const float *w,
                                          float *partial, unsigned k, unsigned n) {
    const unsigned lane = threadIdx.x, warp = threadIdx.y;
    __shared__ float a[128], b[128][32];
    float v = 0.f;
    for (unsigned base = blockIdx.x; base < k; base += 1024) {
        const unsigned t = warp*32+lane;
        if (t < 128) a[t] = x[base+8*t];
        #pragma unroll
        for (unsigned j = warp; j < 128; j += 8)
            if (lane < n) b[j][lane] = w[(size_t)(base+8*j)*n+lane];
        __syncthreads();
        if (!warp && lane < n) {
            #pragma unroll
            for (unsigned j = 0; j < 128; ++j)
                v = fmaf(a[j], b[j][lane], v);
        }
        __syncthreads();
    }
    if (!warp && lane < n) partial[blockIdx.x*32+lane] = v;
}
