// Compile separately so loading the binary16 path never requires SM80.
#include <cuda_fp16.h>
#if __CUDA_ARCH__ >= 800
#include <cuda_bf16.h>
using Scalar = __nv_bfloat16;
#define TE_NAME(x) bf16_##x
#else
using Scalar = __half;
#define TE_NAME(x) fp16_##x
#endif

extern "C" __global__ void TE_NAME(binary)(const Scalar *a, const Scalar *b,
                                            Scalar *out, unsigned count, unsigned op) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = op == 0 ? __hadd_rn(a[i], b[i]) :
             op == 1 ? __hsub_rn(a[i], b[i]) : __hmul_rn(a[i], b[i]);
}

// Tile both inputs. Each thread owns one output and traverses K in order.
// The explicit rounding boundary on the product prevents FMA contraction.
template<bool Wide>
__device__ void product(const Scalar *a, const Scalar *b, Scalar *out,
                        unsigned m, unsigned k, unsigned n) {
    __shared__ Scalar x[16][16], y[16][16];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const size_t col = (size_t)blockIdx.x * 16 + tx;
    for (size_t row = (size_t)blockIdx.y * 16 + ty; row - ty < m;
         row += (size_t)gridDim.y * 16) {
        Scalar sum = Scalar(0.f);
        float wide = 0.f;
        for (size_t base = 0; base < k; base += 16) {
            x[ty][tx] = row < m && base + tx < k ? a[row*k + base + tx] : Scalar(0.f);
            y[ty][tx] = col < n && base + ty < k ? b[(base + ty)*n + col] : Scalar(0.f);
            __syncthreads();
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                if (base + i < k) {
                    Scalar p = __hmul_rn(x[ty][i], y[i][tx]);
                    if (Wide) wide = __fadd_rn(wide, float(p));
                    else sum = __hadd_rn(sum, p);
                }
            }
            __syncthreads();
        }
        if (row < m && col < n) out[row*n + col] = Wide ? Scalar(wide) : sum;
    }
}

extern "C" __global__ void TE_NAME(matmul)(const Scalar *a, const Scalar *b,
                                            Scalar *out, unsigned m, unsigned k, unsigned n) {
    product<false>(a, b, out, m, k, n);
}
extern "C" __global__ void TE_NAME(matmul_f32)(const Scalar *a, const Scalar *b,
                                                Scalar *out, unsigned m, unsigned k, unsigned n) {
    product<true>(a, b, out, m, k, n);
}
