#include "wave.h"

// Signed packed dot product for the Q8 vector kernel. Use the same four
// signed byte products on GPUs without a native dot instruction.
__device__ inline int te_dot4(unsigned x, unsigned y, int acc) {
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        acc += (int)(signed char)(x >> (8*i)) * (int)(signed char)(y >> (8*i));
    return acc;
}
#define __dp4a te_dot4
#include "matmul.cu"

// Keep packed storage even without rocBLAS. Each workgroup shares both
// inputs across 16 rows and columns, with Float32 multiply-accumulation.
extern "C" __global__ void bf16_gemm(
    const unsigned short *w, const unsigned short *x, float *out,
    unsigned rows, unsigned k, unsigned m, unsigned long long start, unsigned trans) {
    __shared__ float left[16][16];
    __shared__ float right[16][17];
    const unsigned i = threadIdx.y, j = threadIdx.x;
    const unsigned r = 16 * blockIdx.y + i, c = 16 * blockIdx.x + j;
    float sum = 0.f;
    // Dispatch requires k to be a multiple of 128.
    for (unsigned tile = 0; tile < k; tile += 16) {
        const size_t wi = start + (size_t)r * k + tile + j;
        left[i][j] = r < rows ? __uint_as_float((unsigned)w[wi] << 16) : 0.f;
        if (trans) {
            const unsigned col = 16 * blockIdx.x + i;
            const size_t xi = (size_t)col * k + tile + j;
            right[j][i] = col < m ? __uint_as_float((unsigned)x[xi] << 16) : 0.f;
        } else {
            const size_t xi = (size_t)(tile + i) * m + c;
            right[i][j] = c < m ? __uint_as_float((unsigned)x[xi] << 16) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (unsigned d = 0; d < 16; ++d)
            sum = fmaf(left[i][d], right[d][j], sum);
        __syncthreads();
    }
    if (r < rows && c < m) out[(size_t)r * m + c] = sum;
}
