#pragma once
#include <math.h>

// Model-independent row operations. Inputs are contiguous F32 matrices.
// Q8_1 requires complete 32-value blocks along the last dimension and
// 36 output bytes per block. Use 256 threads per block for RMSNorm.

__device__ __forceinline__ float rms_factor(const float *x, unsigned width, float epsilon) {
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
    return 1.f / sqrtf(sums[0] * (1.f / width) + epsilon);
}

#include "../../tensor-engine-cuda/kernels/q81_pack.cuh"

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

__device__ __forceinline__ float swiglu(float gate, float up) {
    return gate * (1.f / (1.f + expf(-gate))) * up;
}

extern "C" __global__ void silu_mul(const float *gate, const float *up, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = swiglu(gate[i],up[i]);
}

// The leading dimensions can represent tokens, batches or routed rows.
// A complete warp computes one block. No F32 product is written to memory.
extern "C" __global__ void swiglu_q81(const float *gate, const float *up,
                                     signed char *out, unsigned count, unsigned width) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= count) return;
    signed char *row = out + (size_t)(i/width)*(width/32*36);
    pack_warp(swiglu(gate[i],up[i]),row,i%width,width);
}
