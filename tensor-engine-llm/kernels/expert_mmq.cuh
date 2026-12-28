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

// Eight warps share a 64 x 128 product. A warp accumulates 16 rows by
// 64 columns. In the fused path its two halves hold gate and up.
template<bool fused>
__device__ __forceinline__ void expert_mmq(
    const signed char *x, const signed char *w, const signed char *up,
    const unsigned *ids, void *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    const Q81Tile &tile = reinterpret_cast<const Q81Tile *>(ids+pairs)[blockIdx.z*gridDim.y+blockIdx.y];
    const unsigned count = tile.count;
    if (!count) return;
    const unsigned warp = threadIdx.y, lane = threadIdx.x, tid = warp*32+lane;
    const unsigned r = warp/2*16, col = (blockIdx.x*2+warp%2)*(fused ? 32 : 64);
    const unsigned group = lane/4, pair = lane%4*2;
    const size_t size = (size_t)(gridDim.y-128)*n*k;
    // 64 signed bytes and two packed half scales. An odd stride spreads
    // consecutive rows over shared memory banks.
    __shared__ __align__(16) unsigned data[192][17];
    float sum[8][2][2] = {};
    const unsigned src = tid/4;
    const unsigned dst = src < count ? tile.rows[src] : 0;
    const signed char *input = x+(size_t)(dst/divisor)*(k/32*36);
    const unsigned c = blockIdx.x*128+src;
    for (unsigned base=0; base<k; base+=64) {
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
        if (r<count && col<n) {
            #pragma unroll
            for (unsigned t=0; t<2; ++t) {
                float sa[2];
                unsigned ax[2][2];
                #pragma unroll
                for (unsigned i=0; i<2; ++i) {
                    const unsigned *p = data[r+group+8*i];
                    sa[i] = __half2float(__ushort_as_half(p[16]>>(16*t)));
                    ax[i][0] = p[t*8+lane%4];
                    ax[i][1] = p[t*8+lane%4+4];
                }
                #pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    const unsigned bank = 64+warp%2*64+j*8;
                    const unsigned *p = data[bank+group];
                    int dot[2][2] = {};
                    #pragma unroll
                    for (unsigned z=0; z<2; ++z) {
                        const unsigned bx = p[t*8+lane%4+z*4];
                        #pragma unroll
                        for (unsigned i=0; i<2; ++i)
                            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                                : "+r"(dot[i][0]), "+r"(dot[i][1]) : "r"(ax[i][z]), "r"(bx));
                    }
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
        __syncthreads();
    }
    if (r>=count || col>=n) return;
    if (fused) {
        // Reuse each warp's share of the tile to transpose 8 x 32 values
        // into complete quantization blocks.
        float *tmp = reinterpret_cast<float *>(data)+warp*256;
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
