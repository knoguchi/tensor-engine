#pragma once
#include <hip/hip_runtime.h>

// The shared kernels assign one logical row to 32 lanes. Set the shuffle
// width explicitly on wave64 devices, preserving the 8-lane Q8 subgroups.
template<class T> __device__ inline T te_down(T value, unsigned delta, int width = 32) {
    return __shfl_down(value, delta, width);
}
template<class T> __device__ inline T te_xor(T value, int delta, int width = 32) {
    return __shfl_xor(value, delta, width);
}
#define __shfl_down_sync(mask, ...) te_down(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) te_xor(__VA_ARGS__)
#define __shfl_sync(mask, value, lane) __shfl(value, lane, 32)
