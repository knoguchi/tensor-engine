// Q8_1 rows contain K codes then one half pair per block. Q8_0 columns
// are split into contiguous codes and a separate bank of half scales.
__device__ inline float q81_dot(const signed char *x, const signed char *w,
                                size_t row, size_t col, unsigned k, size_t cols) {
    const signed char *a = x + row * (k / 32 * 36);
    const signed char *b = w + col * k;
    const auto *scales = reinterpret_cast<const unsigned short *>(w + cols * k);
    float sum = 0.f;
    for (unsigned base = 0; base < k; base += 32) {
        int dot = 0;
        #pragma unroll
        for (unsigned j = 0; j < 32; j += 4) {
            unsigned av, bv;
            __builtin_memcpy(&av, a + base + j, sizeof(av));
            __builtin_memcpy(&bv, b + base + j, sizeof(bv));
            dot = te_dot4(av, bv, dot);
        }
        const float sa = activation_scale(a, k, base);
        const float sb = half_to_float(scales[col * (k / 32) + base / 32]);
        sum = fmaf((float)dot, sa * sb, sum);
    }
    return sum;
}

template<unsigned M, unsigned N>
__device__ inline void q81_tile(const signed char *x, const signed char *w,
                                float *out, unsigned m, unsigned k, unsigned n) {
    const unsigned tid = threadIdx.y * 32 + threadIdx.x;
    for (unsigned i = tid; i < M * N; i += blockDim.y * 32) {
        unsigned row = blockIdx.z * M + i / N;
        unsigned col = blockIdx.x * N + i % N;
        if (row < m && col < n)
            out[(size_t)row * n + col] = q81_dot(x, w, row, col, k, n);
    }
}
#define TE_DENSE(name, M, N) \
extern "C" __global__ void name(const signed char *x, const signed char *w, \
        float *out, unsigned m, unsigned k, unsigned n) { \
    q81_tile<M,N>(x, w, out, m, k, n); \
}
TE_DENSE(q81_matrix, 32, 32)
TE_DENSE(q81_dense_32x32, 32, 32)
TE_DENSE(q81_dense_32x64, 32, 64)
TE_DENSE(q81_dense_64x128, 64, 128)
#undef TE_DENSE

// The shared routing kernel creates one descriptor per 64 selected rows.
// Each block computes 128 columns. A zeroed destination permits duplicate
// routes to be summed, with optional per-route factors.
__device__ inline void routed(const signed char *x, const signed char *w,
        const unsigned *ids, float *out, unsigned pairs, unsigned divisor,
        unsigned k, unsigned n, unsigned selections, const float *weights) {
    const auto *tiles = reinterpret_cast<const Q81Tile *>(ids + pairs);
    const auto &tile = tiles[(size_t)blockIdx.z * gridDim.y + blockIdx.y];
    const unsigned tid = threadIdx.y * 32 + threadIdx.x;
    const unsigned col = blockIdx.x * 128 + tid % 128;
    if (col >= n) return;
    for (unsigned r = tid / 128; r < tile.count; r += 2) {
        const unsigned route = tile.rows[r];
        const float value = q81_dot(x, w, route / divisor, (size_t)tile.group_id * n + col,
                                    k, (size_t)(gridDim.y - 128) * n);
        if (selections) {
            atomicAdd(out + (size_t)(route / selections) * n + col,
                      weights ? value * weights[route] : value);
        } else {
            out[(size_t)route * n + col] = value;
        }
    }
}

extern "C" __global__ void q81_grouped(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n) {
    routed(x,w,ids,out,pairs,divisor,k,n,0,nullptr);
}
extern "C" __global__ void q81_grouped_sum(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n,
    unsigned selections) {
    routed(x,w,ids,out,pairs,divisor,k,n,selections,nullptr);
}
extern "C" __global__ void q81_grouped_weighted_sum(const signed char *x, const signed char *w,
    const unsigned *ids, float *out, unsigned pairs, unsigned divisor, unsigned k, unsigned n,
    unsigned selections, const float *weights) {
    routed(x,w,ids,out,pairs,divisor,k,n,selections,weights);
}
