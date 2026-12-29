// One descriptor per 64 routed rows. Each 8192-route chunk has room
// for 128 full tiles and one extra tile per expert.
struct Q81Tile {
    unsigned expert, count, rows[64];
};
static_assert(sizeof(Q81Tile) == 66*sizeof(unsigned));

extern "C" __global__ void q81_routes(unsigned *ids, unsigned pairs) {
    const unsigned expert = blockIdx.y;
    const unsigned tid = threadIdx.y*32 + threadIdx.x;
    const unsigned base = blockIdx.z*8192;
    __shared__ unsigned lower[4], counts[4], cursor;
    unsigned less = 0, equal = 0;
    for (unsigned i = base+tid; i < min(pairs,base+8192); i += 128) {
        less += ids[i] < expert;
        equal += ids[i] == expert;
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
    const unsigned start = (lower[0]+lower[1]+lower[2]+lower[3])/64 + expert;
    const unsigned count = counts[0]+counts[1]+counts[2]+counts[3];
    const unsigned end = expert+1 == gridDim.y ? 128+gridDim.y :
        (lower[0]+lower[1]+lower[2]+lower[3]+count)/64+expert+1;
    Q81Tile *tiles = reinterpret_cast<Q81Tile *>(ids+pairs) + blockIdx.z*(128+gridDim.y);
    for (unsigned i = start+tid; i < end; i += 128) {
        tiles[i].expert = expert;
        tiles[i].count = min(64u,count-min(count,(i-start)*64));
    }
    if (!tid) cursor = 0;
    __syncthreads();
    // Independent route outputs are scattered back to their original slots.
    for (unsigned i = base+tid; i < min(pairs,base+8192); i += 128) {
        if (ids[i] == expert) {
            const unsigned slot = atomicAdd(&cursor,1u);
            tiles[start+slot/64].rows[slot%64] = i;
        }
    }
}

#if __CUDA_ARCH__ >= 800
// Resolve scattered route addresses once, before entering the pipeline.
struct ExpertSources {
    const signed char *x, *w[2], *scales;
};

template<bool fused>
__device__ __forceinline__ ExpertSources expert_sources(
    const Q81Tile &tile, const signed char *x, const signed char *w,
    const signed char *up, unsigned divisor, unsigned k, unsigned n) {
    const unsigned tid = threadIdx.y*32+threadIdx.x, src = tid/4, part = tid%4;
    const size_t size = (size_t)(gridDim.y-128)*n*k;
    const unsigned dst = src<tile.count ? tile.rows[src] : 0;
    ExpertSources p = {};
    p.x = x+(size_t)(dst/divisor)*(k/32*36)+part*16;
    #pragma unroll
    for (unsigned i=0; i<2; ++i) {
        const unsigned j = fused ? blockIdx.x*64+i*32+src%32 : min(blockIdx.x*128+src+i*64,n-1);
        const signed char *bank = fused && src>=32 ? up : w;
        p.w[i] = bank+((size_t)tile.expert*n+j)*k+part*16;
    }
    if (tid<64) {
        const unsigned row = tid<tile.count ? tile.rows[tid] : 0;
        p.scales = x+(size_t)(row/divisor)*(k/32*36)+k;
    } else if (tid<192) {
        const unsigned j = tid-64;
        const unsigned idx = fused ? blockIdx.x*64+j/64*32+j%32 : min(blockIdx.x*128+j,n-1);
        const signed char *bank = fused && j%64>=32 ? up : w;
        p.scales = bank+size+((size_t)tile.expert*n+idx)*(k/16);
    }
    return p;
}

// The code rows are 16-byte aligned. A Q8_1 row with K=64 mod 128
// has only 8-byte alignment, so issue two smaller copies in that case.
template<int bytes, bool cache_l1 = true>
__device__ __forceinline__ void stage_copy(unsigned *dst, const signed char *src) {
    const unsigned addr = __cvta_generic_to_shared(dst);
    // Down streams 64 codes per stage. Request the adjacent half
    // of the cache line for the following stage as well.
    if (!cache_l1)
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(addr), "l"(src), "n"(bytes) : "memory");
}

__device__ __forceinline__ uint4 expert_ldmatrix(const unsigned *row) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(unsigned(__cvta_generic_to_shared(row))));
    return v;
}

// Four 16-byte fragments per row. Keeping scales separate lets one
// aligned load fetch the scales for adjacent output columns.
struct __align__(16) ExpertStage {
    unsigned codes[192][16];
    unsigned scales[256]; // 64 Q8_1 rows × two words, 128 Q8_0 rows × one
};

// Map eight rows of aligned four-word vectors onto all 32 shared banks.
__device__ __forceinline__ unsigned code_col(unsigned row, unsigned part) {
    return (part ^ (row/2%4))*4;
}

// Gate/up reuses token rows across selected experts. Down reads a
// separate row for every route, so bypass L1 on its full code loads.
template<bool fused>
__device__ __forceinline__ void stage_expert(
    ExpertStage &stage, const ExpertSources &p, unsigned k, unsigned base) {
    const unsigned tid = threadIdx.y*32+threadIdx.x, src = tid/4, part = tid%4;
    if (k%128 == 0)
        stage_copy<16,fused>(&stage.codes[src][code_col(src,part)],p.x+base);
    else {
        stage_copy<8>(&stage.codes[src][code_col(src,part)],p.x+base);
        stage_copy<8>(&stage.codes[src][code_col(src,part)+2],p.x+base+8);
    }
    stage_copy<16,fused>(&stage.codes[64+src][code_col(src,part)],p.w[0]+base);
    stage_copy<16,fused>(&stage.codes[128+src][code_col(src,part)],p.w[1]+base);
    if (tid<64)
        stage_copy<8>(&stage.scales[tid*2],p.scales+base/8);
    else if (tid<192)
        stage_copy<4>(&stage.scales[64+tid],p.scales+base/16);
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

// The warp writes four adjacent pairs on each of eight rows.
// XOR separates their banks, and is its own inverse when packing.
__device__ __forceinline__ unsigned pack_index(unsigned row, unsigned col) {
#if __CUDA_ARCH__ >= 800
    col ^= row%4*8 + row/4;
#endif
    return row*32+col;
}

// Eight warps share a 64 x 128 product. A warp accumulates 16 rows by
// 64 columns. In the fused path its two halves hold gate and up.
template<bool fused>
__device__ __forceinline__ void expert_mmq(
    const signed char *x, const signed char *w, const signed char *up,
    const unsigned *ids, void *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    unsigned index = blockIdx.z*gridDim.y+blockIdx.y;
#if __CUDA_ARCH__ >= 800
    // Routes are sorted by expert within each chunk. Visit the same
    // tile ordinal across chunks before advancing to the next ordinal.
    // Similar route counts then put blocks sharing weights close together.
    if (!fused) index = (index%gridDim.z)*gridDim.y + index/gridDim.z;
#endif
    const Q81Tile &tile = reinterpret_cast<const Q81Tile *>(ids+pairs)[index];
    const unsigned count = tile.count;
    if (!count) return;
    const unsigned warp = threadIdx.y, lane = threadIdx.x;
    const unsigned r = warp/2*16, col = (blockIdx.x*2+warp%2)*(fused ? 32 : 64);
    const unsigned group = lane/4, pair = lane%4*2;
    float sum[8][2][2] = {};
#if __CUDA_ARCH__ >= 800
    constexpr bool async_copy = true;
    __shared__ ExpertStage stages[fused ? 2 : 3];
    const auto sources = expert_sources<fused>(tile,x,w,up,divisor,k,n);
    stage_expert<fused>(stages[0],sources,k,0);
    // Down keeps two groups in flight. Commit an empty second group
    // for K=64 so wait_group 1 always waits for the current tile.
    if (!fused) {
        if (k>64) stage_expert<false>(stages[1],sources,k,64);
        else asm volatile("cp.async.commit_group;" ::: "memory");
    }
#else
    constexpr bool async_copy = false;
    __shared__ __align__(16) unsigned stages[1][192][17];
    const unsigned tid = warp*32+lane;
    const size_t size = (size_t)(gridDim.y-128)*n*k;
    const unsigned src = tid/4;
    const unsigned dst = src < count ? tile.rows[src] : 0;
    const signed char *input = x+(size_t)(dst/divisor)*(k/32*36);
    const unsigned c = blockIdx.x*128+src;
#endif
    for (unsigned base=0; base<k; base+=64) {
        const unsigned current = async_copy ? (base/64)%(fused ? 2 : 3) : 0;
#if __CUDA_ARCH__ >= 800
        const ExpertStage &stage = stages[current];
        // Each thread waits for its own copies. The block barrier also
        // protects readers of the stage that will be reused next.
        if (fused) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (fused) {
            if (base+64 < k) stage_expert<true>(stages[current^1],sources,k,base+64);
        } else if (base+128 < k) {
            stage_expert<false>(stages[(current+2)%3],sources,k,base+128);
        } else if (base+64 < k) {
            // Drain the last real group on the next iteration.
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#else
        auto data = stages[current];
        const unsigned part = tid%4;
        const signed char *chunk = input+base+part*16;
        uint4 a;
        if (k%128 == 0) {
            a = *reinterpret_cast<const uint4 *>(chunk);
        } else {
            // A 64-wide Q8_1 row has a 72-byte stride.
            const uint2 *v = reinterpret_cast<const uint2 *>(chunk);
            a = make_uint4(v[0].x,v[0].y,v[1].x,v[1].y);
        }
        uint4 b[2];
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            const unsigned j = fused ? blockIdx.x*64+i*32+src%32 : min(c+i*64,n-1);
            const signed char *bank = fused && src>=32 ? up : w;
            const size_t off = ((size_t)tile.expert*n+j)*k+base;
            b[i] = *reinterpret_cast<const uint4 *>(bank+off+part*16);
        }
        if (tid<64) {
            const unsigned row = tid<count ? tile.rows[tid] : 0;
            const signed char *p = x+(size_t)(row/divisor)*(k/32*36)+k+base/8;
            const uint2 s = *reinterpret_cast<const uint2 *>(p);
            data[tid][16] = (s.x&65535u) | (s.y<<16);
        } else if (tid<192) {
            const unsigned j = tid-64;
            const unsigned idx = fused ? blockIdx.x*64+j/64*32+j%32 : min(blockIdx.x*128+j,n-1);
            const signed char *bank = fused && j%64>=32 ? up : w;
            const size_t off = ((size_t)tile.expert*n+idx)*k+base;
            data[tid][16] = *reinterpret_cast<const unsigned *>(bank+size+off/16);
        }
        #pragma unroll
        for (unsigned i=0; i<3; ++i) {
            unsigned *p = &data[src+i*64][part*4];
            const uint4 v = i == 0 ? a : b[i-1];
            p[0]=v.x; p[1]=v.y; p[2]=v.z; p[3]=v.w;
        }
        __syncthreads();
#endif
        if (r<count && col<n) {
            #pragma unroll
            for (unsigned t=0; t<2; ++t) {
                float sa[2];
#if __CUDA_ARCH__ >= 800
                // The four groups of eight lanes provide addresses for
                // the top/bottom rows of A, then the second half of K.
                const unsigned ar = r+lane%16;
                const uint4 a = expert_ldmatrix(&stage.codes[ar][code_col(ar,t*2+lane/16)]);
                sa[0] = __half2float(__ushort_as_half(stage.scales[(r+group)*2+t]));
                sa[1] = __half2float(__ushort_as_half(stage.scales[(r+group+8)*2+t]));
                uint4 b;
#else
                unsigned ax[2][2];
                #pragma unroll
                for (unsigned i=0; i<2; ++i) {
                    const unsigned *p = data[r+group+8*i];
                    sa[i] = __half2float(__ushort_as_half(p[16]>>(16*t)));
                    ax[i][0] = p[t*8+lane%4];
                    ax[i][1] = p[t*8+lane%4+4];
                }
#endif
                #pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    const unsigned bank = 64+warp%2*64+j*8;
                    int dot[2][2] = {};
#if __CUDA_ARCH__ >= 800
                    // A single x4 load supplies both K halves for two
                    // consecutive 8-column B fragments.
                    if (j%2 == 0) {
                        const unsigned br = bank+lane%8+lane/16*8;
                        b = expert_ldmatrix(&stage.codes[br][code_col(br,t*2+lane/8%2)]);
                    }
                    const unsigned b0 = j%2 ? b.z : b.x;
                    const unsigned b1 = j%2 ? b.w : b.y;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(dot[0][0]), "+r"(dot[0][1]), "+r"(dot[1][0]), "+r"(dot[1][1])
                        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
                          "r"(b0), "r"(b1));
#else
                    #pragma unroll
                    for (unsigned z=0; z<2; ++z) {
                        const unsigned bx = data[bank+group][t*8+lane%4+z*4];
                        #pragma unroll
                        for (unsigned i=0; i<2; ++i)
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(dot[i][0]), "+r"(dot[i][1]) : "r"(ax[i][z]), "r"(bx));
                    }
#endif
#if __CUDA_ARCH__ >= 800
                    const uint2 packed = *reinterpret_cast<const uint2 *>(&stage.scales[64+bank+pair]);
#endif
                    #pragma unroll
                    for (unsigned u=0; u<2; ++u) {
#if __CUDA_ARCH__ >= 800
                        const unsigned scales = u ? packed.y : packed.x;
#else
                        const unsigned scales = data[bank+pair+u][16];
#endif
                        const float sb = __half2float(__ushort_as_half(scales>>(16*t)));
                        #pragma unroll
                        for (unsigned i=0; i<2; ++i)
                            sum[j][i][u] = fmaf(float(dot[i][u]),sa[i]*sb,sum[j][i][u]);
                    }
                }
            }
        }
        if (!async_copy) __syncthreads();
    }

    if (r>=count || col>=n) return;
    if (fused) {
        // Reuse each warp's share of the tile to transpose 8 x 32 values
        // into complete quantization blocks.
        // The last loop barrier retired all readers of the other stage.
        // The final iteration never prefetched into it.
        float *tmp = reinterpret_cast<float *>(&stages[async_copy ? (k/64)%2 : 0])+warp*256;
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
    } else {
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            if (r+group+i*8 >= count) continue;
            float *p = static_cast<float *>(out)+(size_t)tile.rows[r+group+i*8]*n+col+pair;
            #pragma unroll
            for (unsigned j=0; j<8; ++j)
                *reinterpret_cast<float2 *>(p+j*8) = make_float2(sum[j][i][0],sum[j][i][1]);
        }
    }
}

extern "C" __global__ void q81_expert_glu(const signed char *x, const signed char *gate,
    const signed char *up, const unsigned *ids, signed char *out,
    unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    expert_mmq<true>(x,gate,up,ids,out,pairs,divisor,k,n);
}

extern "C" __global__ void q81_expert_down(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    expert_mmq<false>(x,w,nullptr,ids,out,pairs,divisor,k,n);
}
