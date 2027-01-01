#pragma once
#include <math.h>

// Pack two values in the operand layout of mma.m16n8k8 on SM 75+.
__device__ __forceinline__ unsigned half_pair(float a, float b) {
#ifdef __HIP_PLATFORM_AMD__
    const _Float16 pair[2] = {(_Float16)a, (_Float16)b};
    return __builtin_bit_cast(unsigned, pair);
#else
    unsigned result;
    asm("{ .reg .f16 lo, hi;\n"
        "cvt.rn.f16.f32 lo, %1; cvt.rn.f16.f32 hi, %2;\n"
        "mov.b32 %0, {lo, hi}; }" : "=r"(result) : "f"(a), "f"(b));
    return result;
#endif
}

// Q8_1 scratch: each row holds K signed bytes followed by K/32 pairs
// of binary16 (scale, sum). Symmetric Q8_0 weights only need the scale.
__device__ __forceinline__ float activation_scale(const signed char *x, unsigned k, unsigned i) {
    const unsigned short h = reinterpret_cast<const unsigned short *>(x+k)[2*(i/32)];
#ifdef __HIP_PLATFORM_AMD__
    return half_to_float(h);
#else
    float s;
    asm("cvt.f32.f16 %0, %1;" : "=f"(s) : "h"(h));
    return s;
#endif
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
