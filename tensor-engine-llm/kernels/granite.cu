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

// One block owns one expert and 64 output columns in a chunk of 1024
// (token, choice) pairs. Only row indices are packed. Each GEMM tile
// reads X in routed order and scatters Y straight to its original rows.
extern "C" __global__ void grouped_expert_gemm(
    const float *x, const float *bank, const float *index_bits, float *out,
    unsigned pairs, unsigned divisor, unsigned k, unsigned n)
{
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned tid = ty * 32 + tx;
    const unsigned expert = blockIdx.y;
    const unsigned col = blockIdx.x * 64 + tx;
    __shared__ unsigned count, rows[1024];
    __shared__ float a[32][17], b[16][64];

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
        float sum[4][2] = {};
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
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned r = tid / 64 + i * 4;
                const unsigned c = tid % 64;
                const unsigned dst = blockIdx.x * 64 + c;
                b[r][c] = base + r < k && dst < n ? w[(base + r) * n + dst] : 0.f;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned z = 0; z < 16; ++z) {
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const float v = a[ty + i * 8][z];
                    sum[i][0] = fmaf(v, b[z][tx], sum[i][0]);
                    sum[i][1] = fmaf(v, b[z][tx + 32], sum[i][1]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = first + ty + i * 8;
            if (r < count) {
                const size_t offset = (size_t)rows[r] * n + col;
                if (col < n) out[offset] = sum[i][0];
                if (col + 32 < n) out[offset + 32] = sum[i][1];
            }
        }
    }
}
