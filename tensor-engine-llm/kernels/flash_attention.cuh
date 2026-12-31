#include <cuda_fp16.h>

// SM75 m16n8k8. Four adjacent lanes hold two columns each of rows
// r and r+8. The accumulator layout also serves as the next A operand.
__device__ __forceinline__ void flash_mma(float (&d)[2][2], unsigned a, unsigned b, unsigned c) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[1][0]), "+f"(d[1][1])
        : "r"(a), "r"(b), "r"(c));
}

__device__ __forceinline__ unsigned flash_half(float a, float b) {
    const half2 h = __floats2half2_rn(a,b);
    return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
}

template<bool transpose>
__device__ __forceinline__ unsigned flash_load(const unsigned *p) {
    unsigned x;
    const unsigned addr = __cvta_generic_to_shared(p);
    if (transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];" : "=r"(x) : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(x) : "r"(addr));
    return x;
}

// Four warps share each 32-row KV tile. Each warp owns 16 queries of
// one head and keeps the online softmax and output numerator in F32.
extern "C" __global__ void flash_prefill(
    const float *q, const float *table, const float *cache, float *out,
    unsigned heads, unsigned kv_heads, unsigned tokens,
    unsigned long long plane, float scale)
{
    constexpr int pitch = 36; // 32 half2 plus padding for shared bank rotation
    __shared__ __align__(16) unsigned keys[32][pitch], vals[32][pitch];
    // A masked zero times NaN in P*V would poison earlier queries.
    // Track the first NaN per column in tiles crossing the causal boundary.
    __shared__ unsigned first_nan[64];
    const unsigned t = threadIdx.x, lane = t%32;
    const unsigned head = blockIdx.x % heads, group = head / (heads/kv_heads);
    const unsigned first = blockIdx.x / heads * 64;
    const unsigned row = first + t/32*16 + lane/4, col = lane%4*2;
    const size_t old = __float_as_uint(table[0]);
    const size_t end = old + min(first+64,tokens);
    if (t < 64) first_nan[t] = ~0u;
    unsigned query[8][2];
    float y[8][2][2] = {}, sum[2] = {}, maximum[2] = {-INFINITY,-INFINITY};
    #pragma unroll
    for (int i=0; i<2; ++i) {
        const unsigned r = min(row+i*8,tokens-1);
        #pragma unroll
        for (int j=0; j<8; ++j) {
            const size_t d = j*8+col;
            const float2 x = *reinterpret_cast<const float2 *>(q+((size_t)r*heads+head)*64+d);
            const float *rot = table+1+(size_t)r*64+d;
            query[j][i] = flash_half(x.x*rot[0]-x.y*rot[1],x.y*rot[0]+x.x*rot[1]);
        }
    }
    __syncthreads();
    for (size_t base=0; base<end; base+=32) {
        // Convert the current tile once without changing the F32 decode cache.
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const unsigned r = t/16+j*8, d = t%16*4;
            const size_t idx = group*64+d;
            float4 k = {}, v = {};
            if (base+r < end) {
                k = *reinterpret_cast<const float4 *>(kv_row(cache,plane,base+r,kv_heads*64,false)+idx);
                v = *reinterpret_cast<const float4 *>(kv_row(cache,plane,base+r,kv_heads*64,true)+idx);
            }
            if (base+31 > old+first) {
                float a[4] = {v.x,v.y,v.z,v.w};
                #pragma unroll
                for (int c=0; c<4; ++c) {
                    if (isnan(a[c])) {
                        atomicMin(&first_nan[d+c],unsigned(base+r));
                        a[c] = 0.f;
                    } else {
                        // Prevent a finite outlier rounding to infinity and
                        // corrupting a masked output via zero times infinity.
                        a[c] = fminf(65504.f,fmaxf(-65504.f,a[c]));
                    }
                }
                v = make_float4(a[0],a[1],a[2],a[3]);
            }
            *reinterpret_cast<uint2 *>(&keys[r][d/2]) = make_uint2(flash_half(k.x,k.y),flash_half(k.z,k.w));
            *reinterpret_cast<uint2 *>(&vals[r][d/2]) = make_uint2(flash_half(v.x,v.y),flash_half(v.z,v.w));
        }
        __syncthreads();
        float s[4][2][2] = {};
        #pragma unroll
        for (int j=0; j<8; ++j) {
            #pragma unroll
            for (int k=0; k<4; ++k)
                flash_mma(s[k],query[j][0],query[j][1],flash_load<false>(&keys[k*8+lane%8][j*4]));
        }
        unsigned p[4][2];
        #pragma unroll
        for (int i=0; i<2; ++i) {
            float m = maximum[i];
            #pragma unroll
            for (int k=0; k<4; ++k) {
                #pragma unroll
                for (int c=0; c<2; ++c) {
                    float &z = s[k][i][c];
                    z = base+k*8+col+c <= old+row+i*8 ? z*scale : -INFINITY;
                    m = fmaxf(m,z);
                }
            }
            m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
            m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
            const float adjust = __expf(maximum[i]-m);
            maximum[i] = m;
            sum[i] *= adjust;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                y[j][i][0] *= adjust;
                y[j][i][1] *= adjust;
            }
            #pragma unroll
            for (int k=0; k<4; ++k) {
                const float a = __expf(s[k][i][0]-m), b = __expf(s[k][i][1]-m);
                sum[i] += a+b;
                p[k][i] = flash_half(a,b);
            }
        }
        #pragma unroll
        for (int k=0; k<4; ++k) {
            #pragma unroll
            for (int j=0; j<8; ++j)
                flash_mma(y[j],p[k][0],p[k][1],flash_load<true>(&vals[k*8+lane%8][j*4]));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<2; ++i) {
        float z = sum[i];
        z += __shfl_xor_sync(0xffffffff,z,1);
        z += __shfl_xor_sync(0xffffffff,z,2);
        const unsigned r = row+i*8;
        if (r < tokens) {
            const float inv = 1.f/z;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const size_t idx = ((size_t)r*heads+head)*64+j*8+col;
                const unsigned d = j*8+col;
                *reinterpret_cast<float2 *>(out+idx) = make_float2(
                    first_nan[d] <= old+r ? NAN : y[j][i][0]*inv,
                    first_nan[d+1] <= old+r ? NAN : y[j][i][1]*inv);
            }
        }
    }
}
