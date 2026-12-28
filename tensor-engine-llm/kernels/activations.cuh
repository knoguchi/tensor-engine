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

// Pack two values in the operand layout of mma.m16n8k8 on SM 75+.
__device__ __forceinline__ unsigned half_pair(float a, float b) {
    unsigned result;
    asm("{ .reg .f16 lo, hi;\n"
        "cvt.rn.f16.f32 lo, %1; cvt.rn.f16.f32 hi, %2;\n"
        "mov.b32 %0, {lo, hi}; }" : "=r"(result) : "f"(a), "f"(b));
    return result;
}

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
