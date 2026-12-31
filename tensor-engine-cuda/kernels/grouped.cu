#ifndef __HIP_PLATFORM_AMD__
#include <cuda_fp16.h>
#endif
#include "grouped_mmq.cuh"

// Copy into the route workspace without modifying the producer's buffer.
// Substitute a valid group so every output is initialized even on error.
// The graph reports the sticky index error at the next finish.
extern "C" __global__ void q81_checked_ids(const unsigned *ids, unsigned *routes,
    unsigned *status, unsigned pairs, unsigned groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned id = ids[i];
    if (id >= groups) atomicExch(status, 1u);
    routes[i] = id < groups ? id : 0;
}

extern "C" __global__ void q81_routes(unsigned *ids, unsigned pairs) {
    const unsigned group_id = blockIdx.y;
    const unsigned tid = threadIdx.y*32 + threadIdx.x;
    const unsigned base = blockIdx.z*8192;
    __shared__ unsigned lower[4], counts[4], cursor;
    unsigned less = 0, equal = 0;
    for (unsigned i = base+tid; i < min(pairs,base+8192); i += 128) {
        less += ids[i] < group_id;
        equal += ids[i] == group_id;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        less += __shfl_down_sync(0xffffffff,less,d);
        equal += __shfl_down_sync(0xffffffff,equal,d);
    }
    if (!threadIdx.x) {
        lower[threadIdx.y] = less;
        counts[threadIdx.y] = equal;
    }
    __syncthreads();
    const unsigned start = (lower[0]+lower[1]+lower[2]+lower[3])/64 + group_id;
    const unsigned count = counts[0]+counts[1]+counts[2]+counts[3];
    const unsigned end = group_id+1 == gridDim.y ? 128+gridDim.y :
        (lower[0]+lower[1]+lower[2]+lower[3]+count)/64+group_id+1;
    Q81Tile *tiles = reinterpret_cast<Q81Tile *>(ids+pairs) + blockIdx.z*(128+gridDim.y);
    for (unsigned i = start+tid; i < end; i += 128) {
        tiles[i].group_id = group_id;
        tiles[i].count = min(64u,count-min(count,(i-start)*64));
    }
    if (!tid) cursor = 0;
    __syncthreads();
    // Independent route outputs are scattered back to their original slots.
    for (unsigned i = base+tid; i < min(pairs,base+8192); i += 128) {
        if (ids[i] == group_id) {
            const unsigned slot = atomicAdd(&cursor,1u);
            tiles[start+slot/64].rows[slot%64] = i;
        }
    }
}

#ifdef __HIP_PLATFORM_AMD__
#include "q81.h"
#else
struct MatrixOutput {
    static constexpr bool paired = false;
    __device__ static __forceinline__ void store(const Q81Tile &tile, unsigned r,
        unsigned col, unsigned n, const float (&sum)[8][2][2], float *, void *out) {
        const unsigned lane = threadIdx.x, group = lane/4, pair = lane%4*2;
        const unsigned count = tile.count;
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            if (r+group+i*8 >= count) continue;
            float *p = static_cast<float *>(out)+(size_t)tile.rows[r+group+i*8]*n+col+pair;
            #pragma unroll
            for (unsigned j=0; j<8; ++j)
                *reinterpret_cast<float2 *>(p+j*8) = make_float2(sum[j][i][0],sum[j][i][1]);
        }
    }
};

extern "C" __global__ void q81_grouped(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    grouped_mmq<MatrixOutput>(x,w,nullptr,ids,out,pairs,divisor,k,n);
}

// Independent matrix tiles can contribute to the same original row.
// Scatter directly to a zeroed accumulator, including repeated selections.
struct SumOutput {
    static constexpr bool paired = false;
    float *values;
    unsigned selections;
    const float *weights;

    __device__ static __forceinline__ void store(const Q81Tile &tile, unsigned r,
        unsigned col, unsigned n, const float (&sum)[8][2][2], float *, SumOutput out) {
        const unsigned lane = threadIdx.x;
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            const unsigned slot = r+lane/4+i*8;
            if (slot >= tile.count) continue;
            const unsigned route = tile.rows[slot];
            const float scale = out.weights ? out.weights[route] : 1.f;
            float *p = out.values+(size_t)(route/out.selections)*n+col+lane%4*2;
            #pragma unroll
            for (unsigned j=0; j<8; ++j) {
                atomicAdd(p+j*8, sum[j][i][0]*scale);
                atomicAdd(p+j*8+1, sum[j][i][1]*scale);
            }
        }
    }
};

extern "C" __global__ void q81_grouped_sum(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n,
    unsigned selections) {
    grouped_mmq<SumOutput>(x,w,nullptr,ids,SumOutput{out,selections,nullptr},pairs,divisor,k,n);
}

extern "C" __global__ void q81_grouped_weighted_sum(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n,
    unsigned selections, const float *weights) {
    grouped_mmq<SumOutput>(x,w,nullptr,ids,SumOutput{out,selections,weights},pairs,divisor,k,n);
}
#endif
