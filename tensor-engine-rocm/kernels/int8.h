// The common dispatcher assigns each 32-lane subgroup a 16 x 32
// output tile. Each lane owns a column and visits all sixteen rows.
template<bool accumulate>
__device__ inline void mma_i8(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned rows, unsigned n, unsigned m, unsigned blocks, unsigned period)
{
    const unsigned col = (blockIdx.x * blockDim.y + threadIdx.y) * 32 + threadIdx.x;
    if (col >= m) return;
    for (unsigned row = blockIdx.y * 16; row < min(rows, blockIdx.y * 16 + 16); ++row) {
        const unsigned src = period ? row % period : row;
        const size_t dst = (size_t)row * m + col;
        float sum = accumulate ? out[dst] : 0.f;
        for (unsigned b = 0; b < blocks; ++b) {
            int dot = 0;
            #pragma unroll
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned k = b * 32 + j;
                dot += (int)q[(size_t)src * n + k] * (int)w[(size_t)k * m + col];
            }
            sum = fmaf((float)dot, scales[(size_t)src * blocks + b], sum);
        }
        out[dst] = sum;
    }
}
