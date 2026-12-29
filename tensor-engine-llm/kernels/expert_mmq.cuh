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

#if __CUDA_ARCH__ >= 800
// The code rows are 16-byte aligned. A Q8_1 row with K=64 mod 128
// has only 8-byte alignment, so issue two smaller copies in that case.
template<int bytes>
__device__ __forceinline__ void stage_copy(unsigned *dst, const signed char *src) {
    const unsigned addr = __cvta_generic_to_shared(dst);
    if (bytes == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(addr), "l"(src), "n"(bytes) : "memory");
}

__device__ __forceinline__ void stage_expert(
    unsigned data[][20], const ExpertSources &p, unsigned k, unsigned base) {
    const unsigned tid = threadIdx.y*32+threadIdx.x, src = tid/4, part = tid%4;
    if (k%128 == 0)
        stage_copy<16>(&data[src][part*4],p.x+base);
    else {
        stage_copy<8>(&data[src][part*4],p.x+base);
        stage_copy<8>(&data[src][part*4+2],p.x+base+8);
    }
    stage_copy<16>(&data[64+src][part*4],p.w[0]+base);
    stage_copy<16>(&data[128+src][part*4],p.w[1]+base);
    if (tid<64)
        stage_copy<8>(&data[tid][16],p.scales+base/8);
    else if (tid<192)
        stage_copy<4>(&data[tid][16],p.scales+base/16);
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#else
// Turing uses the original single-buffer layout and synchronous stores.
__device__ __forceinline__ void stage_expert(
    unsigned data[][17], const ExpertSources &p, unsigned k, unsigned base) {
    const unsigned tid = threadIdx.y*32+threadIdx.x, src = tid/4, part = tid%4;
    const signed char *chunk = p.x+base;
    uint4 a;
    if (k%128 == 0) {
        a = *reinterpret_cast<const uint4 *>(chunk);
    } else {
        const uint2 *v = reinterpret_cast<const uint2 *>(chunk);
        a = make_uint4(v[0].x,v[0].y,v[1].x,v[1].y);
    }
    if (tid<64) {
        const uint2 s = *reinterpret_cast<const uint2 *>(p.scales+base/8);
        data[tid][16] = (s.x&65535u) | (s.y<<16);
    } else if (tid<192) {
        data[tid][16] = *reinterpret_cast<const unsigned *>(p.scales+base/16);
    }
    #pragma unroll
    for (unsigned i=0; i<3; ++i) {
        unsigned *dest = &data[src+i*64][part*4];
        const uint4 v = i == 0 ? a : *reinterpret_cast<const uint4 *>(p.w[i-1]+base);
        dest[0]=v.x; dest[1]=v.y; dest[2]=v.z; dest[3]=v.w;
    }
}
#endif

// Eight warps share a 64 x 128 product. A warp accumulates 16 rows by
// 64 columns. In the fused path its two halves hold gate and up.
template<bool fused>
__device__ __forceinline__ void expert_mmq(
    const signed char *x, const signed char *w, const signed char *up,
    const unsigned *ids, void *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    const Q81Tile &tile = reinterpret_cast<const Q81Tile *>(ids+pairs)[blockIdx.z*gridDim.y+blockIdx.y];
    const unsigned count = tile.count;
    if (!count) return;
    const unsigned warp = threadIdx.y, lane = threadIdx.x;
    const unsigned r = warp/2*16, col = (blockIdx.x*2+warp%2)*(fused ? 32 : 64);
    const unsigned group = lane/4, pair = lane%4*2;
    const auto sources = expert_sources<fused>(tile,x,w,up,divisor,k,n);
    float sum[8][2][2] = {};
#if __CUDA_ARCH__ >= 800
    // Each stage holds 64 activation and 128 weight rows. Padding keeps
    // 16-byte code copies aligned and leaves Q8_1 scale/sum pairs intact.
    constexpr bool async_copy = true;
    __shared__ __align__(16) unsigned stages[2][192][20];
    stage_expert(stages[0],sources,k,0);
#else
    constexpr bool async_copy = false;
    __shared__ __align__(16) unsigned stages[1][192][17];
#endif
    for (unsigned base=0; base<k; base+=64) {
        const unsigned current = async_copy ? (base/64)%2 : 0;
        auto data = stages[current];
#if __CUDA_ARCH__ >= 800
        // Each thread waits for its own copies. The block barrier also
        // protects readers of the stage that will be reused next.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base+64 < k) stage_expert(stages[current^1],sources,k,base+64);
#else
        stage_expert(data,sources,k,base);
        __syncthreads();
#endif
        if (r<count && col<n) {
            #pragma unroll
            for (unsigned t=0; t<2; ++t) {
                float sa[2];
                unsigned ax[2][2];
                #pragma unroll
                for (unsigned i=0; i<2; ++i) {
                    const unsigned *p = data[r+group+8*i];
                    sa[i] = __half2float(__ushort_as_half(async_copy ? p[16+t] : p[16]>>(16*t)));
                    ax[i][0] = p[t*8+lane%4];
                    ax[i][1] = p[t*8+lane%4+4];
                }
                #pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    const unsigned bank = 64+warp%2*64+j*8;
                    const unsigned *p = data[bank+group];
                    int dot[2][2] = {};
#if __CUDA_ARCH__ >= 800
                    const unsigned *bp = p+t*8+lane%4;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(dot[0][0]), "+r"(dot[0][1]), "+r"(dot[1][0]), "+r"(dot[1][1])
                        : "r"(ax[0][0]), "r"(ax[1][0]), "r"(ax[0][1]), "r"(ax[1][1]),
                          "r"(bp[0]), "r"(bp[4]));
#else
                    #pragma unroll
                    for (unsigned z=0; z<2; ++z) {
                        const unsigned bx = p[t*8+lane%4+z*4];
                        #pragma unroll
                        for (unsigned i=0; i<2; ++i)
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(dot[i][0]), "+r"(dot[i][1]) : "r"(ax[i][z]), "r"(bx));
                    }
#endif
                    #pragma unroll
                    for (unsigned u=0; u<2; ++u) {
                        const float sb = __half2float(__ushort_as_half(data[bank+pair+u][16]>>(16*t)));
                        #pragma unroll
                        for (unsigned i=0; i<2; ++i)
                            sum[j][i][u] = fmaf(float(dot[i][u]),sa[i]*sb,sum[j][i][u]);
                    }
                }
            }
        }
        if (!async_copy) __syncthreads();
    }
    if (async_copy && fused) __syncthreads();
    if (r>=count || col>=n) return;
    if (fused) {
        // Reuse each warp's share of the tile to transpose 8 x 32 values
        // into complete quantization blocks.
        float *tmp = reinterpret_cast<float *>(stages)+warp*256;
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            #pragma unroll
            for (unsigned j=0; j<4; ++j) {
                #pragma unroll
                for (unsigned u=0; u<2; ++u)
                    tmp[group*32+j*8+pair+u] = swiglu(sum[j][i][u],sum[j+4][i][u]);
            }
            __syncwarp();
            for (unsigned a=0; a<8 && r+i*8+a<count; ++a) {
                const unsigned row = tile.rows[r+i*8+a];
                pack_warp(tmp[a*32+lane],static_cast<signed char *>(out)+(size_t)row*(n/32*36),col+lane,n);
            }
            __syncwarp();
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
