// Warp tiles contain I x J fragments of 8 x 8 outputs. Stage 128 codes
// and four half scales per row, padding the stride to rotate bank indices.
template<unsigned M, unsigned N, unsigned I, unsigned J>
__device__ __forceinline__ void dense_mmq(
    const signed char *x, const signed char *w, float *out, unsigned m, unsigned k, unsigned n) {
    constexpr unsigned threads = M*N/(I*J*2);
    static_assert(threads == 256 && (M+N)%32 == 0 && M+N <= threads);
    static_assert(M%(I*8) == 0 && N%(J*8) == 0);
    constexpr unsigned cols = N/(J*8);
    const unsigned lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
    const unsigned row = blockIdx.z*M, col = blockIdx.x*N;
    const unsigned r = warp/cols*I*8, c = warp%cols*J*8;
    const unsigned g = lane/4, pair = lane%4*2;
    const unsigned stride = k/32*36;
    const signed char *weights = w+(size_t)col*k;
    const signed char *scales = w+(size_t)n*k+(size_t)col*(k/16);
    __shared__ __align__(16) unsigned data[M+N][36];
    float sum[I][J][2] = {};
    // Eight lanes stage a full row. The extra two words after the
    // packed scales keep each shared row aligned for vector stores.
    for (unsigned base=0; base<k; base+=128) {
        #pragma unroll
        for (unsigned h=0; h<(M+N)*8; h+=threads) {
            const unsigned idx = (tid+h)/8, off = base+tid%8*16;
            uint4 v;
            if (idx<M) {
                const signed char *p = x+(size_t)min(row+idx,m-1)*stride+off;
                v = *reinterpret_cast<const uint4 *>(p);
            } else {
                v = *reinterpret_cast<const uint4 *>(weights+(size_t)(idx-M)*k+off);
            }
            unsigned *dest = data[idx]+tid%8*4;
            *reinterpret_cast<uint4 *>(dest) = v;
        }
        {
            // Q8_1 interleaves scales and sums. Only scales enter the dot product.
            const unsigned idx = tid;
            if (idx<M) {
                const signed char *p = x+(size_t)min(row+idx,m-1)*stride+k+base/8;
                const uint4 s = *reinterpret_cast<const uint4 *>(p);
                data[idx][32] = (s.x&65535u) | (s.y<<16);
                data[idx][33] = (s.z&65535u) | (s.w<<16);
            } else if (idx<M+N) {
                const uint2 s = *reinterpret_cast<const uint2 *>(scales+(size_t)(idx-M)*(k/16)+base/16);
                data[idx][32]=s.x; data[idx][33]=s.y;
            }
        }
        __syncthreads();
        // Rescale after each pair of INT8 products, preserving the
        // original order of F32 accumulation for all four groups.
        #pragma unroll
        for (unsigned t=0; t<4; ++t) {
            float sa[I];
            unsigned ax[I][2];
            #pragma unroll
            for (unsigned i=0; i<I; ++i) {
                const unsigned *p = data[r+g+i*8];
                sa[i] = __half2float(__ushort_as_half(p[32+t/2]>>(16*(t%2))));
                ax[i][0] = p[t*8+lane%4];
                ax[i][1] = p[t*8+lane%4+4];
            }
            #pragma unroll
            for (unsigned j=0; j<J; ++j) {
                const unsigned bank = M+c+j*8;
                int dot[I][2] = {};
                #pragma unroll
                for (unsigned z=0; z<2; ++z) {
                    const unsigned bx = data[bank+g][t*8+lane%4+z*4];
                    #pragma unroll
                    for (unsigned i=0; i<I; ++i)
                        asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                            "{%0,%1}, {%2}, {%3}, {%0,%1};"
                            : "+r"(dot[i][0]), "+r"(dot[i][1]) : "r"(ax[i][z]), "r"(bx));
                }
                #pragma unroll
                for (unsigned u=0; u<2; ++u) {
                    const float sb = __half2float(__ushort_as_half(data[bank+pair+u][32+t/2]>>(16*(t%2))));
                    #pragma unroll
                    for (unsigned i=0; i<I; ++i)
                        sum[i][j][u] = fmaf(float(dot[i][u]),sa[i]*sb,sum[i][j][u]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned i=0; i<I; ++i) {
        const unsigned y = row+r+g+i*8;
        if (y>=m) continue;
        float *p = out+(size_t)y*n+col+c+pair;
        #pragma unroll
        for (unsigned j=0; j<J; ++j)
            *reinterpret_cast<float2 *>(p+j*8) = make_float2(sum[i][j][0],sum[i][j][1]);
    }
}

extern "C" __global__ void q81_dense_32x32(
    const signed char *x, const signed char *w, float *out, unsigned m, unsigned k, unsigned n) {
    if (k == 1024)
        dense_mmq<32,32,1,2>(x,w,out,m,1024,n);
    else
        dense_mmq<32,32,1,2>(x,w,out,m,k,n);
}

extern "C" __global__ void q81_dense_32x64(
    const signed char *x, const signed char *w, float *out, unsigned m, unsigned k, unsigned n) {
    if (k == 1024)
        dense_mmq<32,64,2,2>(x,w,out,m,1024,n);
    else
        dense_mmq<32,64,2,2>(x,w,out,m,k,n);
}

// Bound register use so the 64 x 128 tile can keep two blocks resident
// on SM89 without spilling the F32 accumulators.
extern "C" __global__ __launch_bounds__(256, 2) void q81_dense_64x128(
    const signed char *x, const signed char *w, float *out, unsigned m, unsigned k, unsigned n) {
    dense_mmq<64,128,4,4>(x,w,out,m,k,n);
}
