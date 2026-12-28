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
