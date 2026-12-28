#include <math.h>
// No contraction across the original F32 arithmetic boundaries.
extern "C" __global__ void rms(const float *x, const float *weight, float *out,
                              unsigned width, float epsilon) {
    const unsigned lane = threadIdx.x;
    const size_t offset = (size_t)blockIdx.x * width;
    __shared__ float sums[256];
    float sum = 0;
    for (size_t j = lane; j < width; j += blockDim.x) {
        const float v = x[offset + j];
        sum += v * v;
    }
    sums[lane] = sum;
    __syncthreads();
    for (unsigned d = blockDim.x / 2; d; d >>= 1) {
        if (lane < d) sums[lane] += sums[lane + d];
        __syncthreads();
    }
    const float factor = 1.f / sqrtf(sums[0] * (1.f / width) + epsilon);
    for (size_t j = lane; j < width; j += blockDim.x)
        out[offset + j] = x[offset + j] * factor * weight[j];
}

extern "C" __global__ void silu_mul(const float *gate, const float *up, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gate[i] * (1.f / (1.f + expf(-gate[i]))) * up[i];
}

extern "C" __global__ void residual(const float *x, const float *h, float *out,
                                   unsigned n, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + scale * h[i];
}

extern "C" __global__ void rope(const float *x, const float *c, const float *s,
                               float *out, unsigned pairs, unsigned period) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned j = i % period;
    const float a = x[2*i], b = x[2*i+1];
    out[2*i] = a * c[j] - b * s[j];
    out[2*i+1] = b * c[j] + a * s[j];
}

// One block owns one expert and 128 output columns in a chunk of 1024
// (token, choice) pairs. Only row indices are packed. Each GEMM tile
// reads X in routed order and scatters Y straight to its original rows.
extern "C" __global__ void grouped_expert_gemm(
    const float *x, const float *bank, const float *index_bits, float *out,
    unsigned pairs, unsigned divisor, unsigned k, unsigned n)
{
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned tid = ty * 32 + tx;
    const unsigned expert = blockIdx.y;
    const unsigned col = blockIdx.x * 128 + tx;
    __shared__ unsigned count, rows[1024];
    __shared__ float a[32][17], b[16][128];

    if (tid == 0) count = 0;
    __syncthreads();
    for (unsigned j = tid; j < 1024; j += 256) {
        const unsigned pair = blockIdx.z * 1024 + j;
        if (pair < pairs && __float_as_uint(index_bits[pair]) == expert)
            rows[atomicAdd(&count, 1u)] = pair;
    }
    __syncthreads();

    const float *w = bank + (size_t)expert * k * n;
    for (unsigned first = 0; first < count; first += 32) {
        float sum[4][4] = {};
        for (size_t base = 0; base < k; base += 16) {
            // Gate and up share X across choices. Down has one row per pair.
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned r = tid / 16 + i * 16;
                const unsigned c = tid % 16;
                a[r][c] = first + r < count && base + c < k
                    ? x[(size_t)(rows[first + r] / divisor) * k + base + c] : 0.f;
            }
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned r = tid / 128 + i * 2;
                const unsigned c = tid % 128;
                const unsigned dst = blockIdx.x * 128 + c;
                b[r][c] = base + r < k && dst < n ? w[(base + r) * n + dst] : 0.f;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned z = 0; z < 16; ++z) {
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const float v = a[ty + i * 8][z];
                    #pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        sum[i][j] = fmaf(v, b[z][tx + 32 * j], sum[i][j]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = first + ty + i * 8;
            if (r < count) {
                const size_t offset = (size_t)rows[r] * n + col;
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if (col + 32 * j < n) out[offset + 32 * j] = sum[i][j];
            }
        }
    }
}

// One thread owns one output feature. Consecutive lanes read adjacent
// features of the same choice. Preserve the portable graph's F32 order.
extern "C" __global__ void expert_residual(
    const float *residual, const float *down, const float *shares,
    float *out, unsigned count, unsigned width, unsigned choices, float scale)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t first = (size_t)(i / width) * choices;
    const unsigned col = i % width;
    float sum = 0.f;
    for (unsigned j = 0; j < choices; ++j)
        sum += down[(first + j) * width + col] * shares[first + j];
    out[i] = residual[i] + scale * sum;
}

// Keys and values are token-major within a layer. Apply RoPE to new
// keys once, before any query in this step can observe the appended rows.
extern "C" __global__ void append_kv(
    const float *k, const float *v, const float *c, const float *s,
    float *cache, unsigned pairs, unsigned old, unsigned stride, unsigned width,
    unsigned long long plane)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned j = (2*i / stride) * (width/2) + i % (width/2);
    const size_t dst = (size_t)old * stride + 2*i;
    const float a = k[2*i], b = k[2*i+1];
    cache[dst] = a * c[j] - b * s[j];
    cache[dst+1] = b * c[j] + a * s[j];
    cache[plane + dst] = v[2*i];
    cache[plane + dst+1] = v[2*i+1];
}

// Eight warps share one query. Each warp computes a score at a time.
// Online softmax merges 256-key tiles, with constant shared memory.
extern "C" __global__ void causal_attention(
    const float *q, const float *c, const float *s, const float *cache, float *out,
    unsigned old, unsigned heads, unsigned kv_heads, unsigned width,
    unsigned long long plane, float scale)
{
    __shared__ float query[256], scores[256], scratch[256];
    const unsigned t = threadIdx.x, lane = t % 32;
    const unsigned token = blockIdx.x / heads;
    const unsigned head = (blockIdx.x % heads) / (heads / kv_heads);
    const unsigned stride = kv_heads * width;
    const unsigned start = blockIdx.x * width;
    const unsigned visible = old + token + 1;
    if (t < width/2) {
        const unsigned j = token*(width/2) + t;
        const float a = q[start + 2*t], b = q[start + 2*t + 1];
        query[2*t] = a * c[j] - b * s[j];
        query[2*t+1] = b * c[j] + a * s[j];
    }
    __syncthreads();

    const unsigned workers = 256 / width;
    float maximum = -INFINITY, denominator = 0.f, numerator = 0.f;
    for (size_t base = 0; base < visible; base += 256) {
        const unsigned count = min((size_t)256, visible - base);
        const float *keys = cache + base * stride + head * width;
        for (unsigned j = t / 32; j < count; j += 8) {
            float dot = 0.f;
            for (unsigned i = lane; i < width; i += 32)
                dot = fmaf(query[i], keys[(size_t)j * stride + i], dot);
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, d);
            if (lane == 0) scores[j] = dot * scale;
        }
        __syncthreads();
        scratch[t] = t < count ? scores[t] : -INFINITY;
        __syncthreads();
        for (unsigned d = 128; d; d >>= 1) {
            if (t < d) scratch[t] = fmaxf(scratch[t], scratch[t+d]);
            __syncthreads();
        }
        const float next = fmaxf(maximum, scratch[0]);
        const float adjust = expf(maximum - next);
        maximum = next;
        const float weight = t < count ? expf(scores[t] - maximum) : 0.f;
        __syncthreads();
        scratch[t] = scores[t] = weight;
        __syncthreads();
        for (unsigned d = 128; d; d >>= 1) {
            if (t < d) scratch[t] += scratch[t+d];
            __syncthreads();
        }
        denominator = denominator * adjust + scratch[0];
        numerator *= adjust;
        if (t < workers * width) {
            for (unsigned j = t / width; j < count; j += workers)
                numerator = fmaf(scores[j], keys[plane + (size_t)j*stride + t%width], numerator);
        }
        __syncthreads();
    }
    scratch[t] = numerator;
    __syncthreads();
    if (t < width) {
        float value = scratch[t];
        for (unsigned i = 1; i < workers; ++i) value += scratch[i*width + t];
        out[start+t] = value / denominator;
    }
}
