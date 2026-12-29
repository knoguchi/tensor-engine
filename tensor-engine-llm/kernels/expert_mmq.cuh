#include "../../tensor-engine-cuda/kernels/grouped_mmq.cuh"

// The warp writes four adjacent pairs on each of eight rows.
// XOR separates their banks, and is its own inverse when packing.
__device__ __forceinline__ unsigned pack_index(unsigned row, unsigned col) {
#if __CUDA_ARCH__ >= 800
    col ^= row%4*8 + row/4;
#endif
    return row*32+col;
}

struct SwiGluOutput {
    static constexpr bool paired = true;
    __device__ static __forceinline__ void store(const Q81Tile &tile, unsigned r,
        unsigned col, unsigned n, const float (&sum)[8][2][2], float *tmp, void *out) {
        const unsigned lane = threadIdx.x, group = lane/4, pair = lane%4*2;
        const unsigned count = tile.count;
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            #pragma unroll
            for (unsigned j=0; j<4; ++j) {
                #pragma unroll
                for (unsigned u=0; u<2; ++u)
                    tmp[pack_index(group,j*8+pair+u)] = swiglu(sum[j][i][u],sum[j+4][i][u]);
            }
            __syncwarp();
            for (unsigned a=0; a<8 && r+i*8+a<count; ++a) {
                const unsigned row = tile.rows[r+i*8+a];
                pack_warp(tmp[pack_index(a,lane)],static_cast<signed char *>(out)+(size_t)row*(n/32*36),col+lane,n);
            }
            if (!i) __syncwarp();
        }
    }
};

extern "C" __global__ void q81_expert_glu(const signed char *x, const signed char *gate,
    const signed char *up, const unsigned *ids, signed char *out,
    unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    grouped_mmq<SwiGluOutput>(x,gate,up,ids,out,pairs,divisor,k,n);
}
