#define GROUP 32

// One logical warp owns a row and 32 adjacent output columns. Load CSR
// entries cooperatively and broadcast them in canonical order. Tail lanes
// must still participate in the shuffles, even for a single output column.
extern "C" __global__ void csr_product_f32(
    const unsigned *offsets, const unsigned *indices, const float *values,
    const float *rhs, float *out, unsigned rows, unsigned width)
{
    const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    const size_t end = offsets[row + 1];
    for (size_t tile = (size_t)blockIdx.y * 32; tile < width; tile += (size_t)gridDim.y * 32) {
        const size_t col = tile + lane;
        float sum = 0.0f;
        for (size_t start = offsets[row]; start < end; start += 32) {
            const size_t entry = start + lane;
            const unsigned index = entry < end ? indices[entry] : 0;
            const float value = entry < end ? values[entry] : 0.0f;
            const unsigned count = end - start < 32 ? (unsigned)(end - start) : 32;
            for (unsigned i = 0; i < count; ++i) {
                const unsigned k = __shfl_sync(0xffffffffu, index, i);
                const float a = __shfl_sync(0xffffffffu, value, i);
                if (col < width) sum = fmaf(a, rhs[(size_t)k * width + col], sum);
            }
        }
        if (col < width) out[row * width + col] = sum;
    }
}

extern "C" __global__ void matmul_f32(
    const float *lhs, const float *rhs, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lhs_row = lhs_period == 0 ? row : row % lhs_period;
    const float *a = lhs + (size_t)lhs_row * n;
    float sum = 0.0f;
    for (unsigned int i = 0; i < n; i++) {
        sum = fmaf(a[i], rhs[(size_t)i * m + col], sum);
    }
    out[(size_t)row * m + col] = sum;
}

// Matches the packed argument of strided::Call::Conv2d. Bottom and right
// padding extents have already been accounted for in the output shape.
struct Conv2dParams {
    unsigned count, images, channels, height, width, outputs, kh, kw, oh, ow;
    unsigned top, left, sh, sw, dh, dw, groups, x_step, w_step, reserved;
};
static_assert(sizeof(Conv2dParams) == 20 * sizeof(unsigned), "Conv2d argument size");

// Neighboring threads read neighboring pixels for unit stride. Reuse each
// input across a small tile of output channels, without an im2col buffer.
template<unsigned Tile>
__device__ __forceinline__ void conv2d_tile(const float *x, const float *w,
                                           float *out, const Conv2dParams &p)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count / Tile) return;
    const unsigned plane = p.oh * p.ow;
    const unsigned pixel = i % plane, block = i / plane;
    const unsigned frame = block / (p.outputs / Tile);
    const unsigned oc = block % (p.outputs / Tile) * Tile;
    const unsigned row = frame / p.images, image = frame % p.images;
    const unsigned group = oc / (p.outputs / p.groups);
    const unsigned channels = p.channels / p.groups;
    const size_t area = size_t(p.height) * p.width;
    const size_t kernel = size_t(p.kh) * p.kw;
    const size_t filter = channels * kernel;
    x += size_t(row) * p.x_step + (size_t(image) * p.channels + group * channels) * area;
    w += size_t(row) * p.w_step + oc * filter;
    const unsigned y0 = pixel / p.ow * p.sh;
    const unsigned x0 = pixel % p.ow * p.sw;
    float sums[Tile] = {};
    for (unsigned c = 0; c < channels; ++c) {
        for (unsigned r = 0; r < p.kh; ++r) {
            const unsigned y = y0 + r * p.dh;
            if (y < p.top || y - p.top >= p.height) continue;
            for (unsigned s = 0; s < p.kw; ++s) {
                const unsigned col = x0 + s * p.dw;
                if (col < p.left || col - p.left >= p.width) continue;
                const float v = x[c * area + size_t(y - p.top) * p.width + (col - p.left)];
                const size_t tap = c * kernel + size_t(r) * p.kw + s;
                #pragma unroll
                for (unsigned t = 0; t < Tile; ++t)
                    sums[t] = fmaf(v, w[t * filter + tap], sums[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < Tile; ++t)
        out[(size_t(block) * Tile + t) * plane + pixel] = sums[t];
}

extern "C" __global__ void conv2d_f32(const float *x, const float *w,
                                      float *out, Conv2dParams p)
{
    if ((p.outputs / p.groups) % 4 == 0)
        conv2d_tile<4>(x, w, out, p);
    else
        conv2d_tile<1>(x, w, out, p);
}

extern "C" __global__ void matmul_f64(
    const double *lhs, const double *rhs, double *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lhs_row = lhs_period == 0 ? row : row % lhs_period;
    const double *a = lhs + (size_t)lhs_row * n;
    double sum = 0.0;
    for (unsigned int i = 0; i < n; i++) {
        sum = fma(a[i], rhs[(size_t)i * m + col], sum);
    }
    out[(size_t)row * m + col] = sum;
}

/// Rounds one group of up to 32 values of the left operand to 8 bits, as the
/// CPU does: the scale is max|x| / 127, and values are rounded to the nearest
/// integer with ties to even. A group with NaN or infinity gets a NaN scale,
/// and an all-zero group gets scale 0.
extern "C" __global__ void quantize(
    const float *x, signed char *q, float *scales,
    unsigned int rows, unsigned int n, unsigned int blocks)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * blocks) {
        return;
    }
    unsigned int r = idx / blocks;
    unsigned int b = idx % blocks;
    unsigned int start = b * GROUP;
    unsigned int end = min(n, start + GROUP);
    const float *xs = x + (size_t)r * n;
    signed char *qs = q + (size_t)r * n;

    float maxabs = 0.0f;
    bool finite = true;
    for (unsigned int i = start; i < end; i++) {
        float v = xs[i];
        finite = finite && isfinite(v);
        maxabs = fmaxf(maxabs, fabsf(v));
    }
    if (!finite) {
        scales[idx] = __int_as_float(0x7fc00000);
        for (unsigned int i = start; i < end; i++) qs[i] = 0;
        return;
    }
    if (maxabs == 0.0f) {
        scales[idx] = 0.0f;
        for (unsigned int i = start; i < end; i++) qs[i] = 0;
        return;
    }
    float s = maxabs / 127.0f;
    // The same expression as on the CPU, or ties round differently.
    const float inv = 127.0f / maxabs;
    const bool small = !isfinite(inv);
    if (small) {
        // The scale is subnormal, so the reciprocal does not fit in a float.
        s = fmaxf(s, __int_as_float(1));
        if (rintf(maxabs / s) > 127.0f) s = __int_as_float(__float_as_int(s) + 1);
    }
    for (unsigned int i = start; i < end; i++)
        qs[i] = (signed char)rintf(small ? xs[i] / s : xs[i] * inv);
    scales[idx] = s;
}

/// Converts an IEEE 754 half-precision number, given as its bits.
__device__ float half_to_float(unsigned int h) {
    unsigned int sign = (h >> 15) & 1u;
    unsigned int exponent = (h >> 10) & 0x1Fu;
    unsigned int mantissa = h & 0x3FFu;
    float v;
    if (exponent == 0) {
        v = ldexpf((float)mantissa, -24);
    } else if (exponent == 31) {
        v = mantissa ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    } else {
        v = ldexpf((float)(mantissa | 0x400u), (int)exponent - 25);
    }
    return sign ? -v : v;
}

/// Products of quantized rows and `Int8` weights, which are row-major.
extern "C" __global__ void matmul_i8(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int blocks,
    unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lr = lhs_period == 0 ? row : row % lhs_period;
    const signed char *qr = q + (size_t)lr * n;
    const float *sr = scales + (size_t)lr * blocks;
    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks; b++) {
        unsigned int start = b * GROUP;
        unsigned int end = min(n, start + GROUP);
        int isum = 0;
        for (unsigned int i = start; i < end; i++) {
            isum += (int)qr[i] * (int)w[(size_t)i * m + col];
        }
        acc = fmaf((float)isum, sr[b], acc);
    }
    out[(size_t)row * m + col] = acc;
}

#ifdef __HIP_PLATFORM_AMD__
#include "int8.h"
#else
/// A warp computes 16 rows by 32 columns. Both matrix dimensions along
/// the weight axes are multiples of 32. No packed copy of W is needed.
template<bool accumulate>
__device__ __forceinline__ void mma_i8(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned rows, unsigned n, unsigned m, unsigned blocks, unsigned lhs_period)
{
    const unsigned lane = threadIdx.x, group = lane / 4, part = lane % 4;
    const unsigned col = (blockIdx.x * blockDim.y + threadIdx.y) * 32;
    if (col >= m) return; // warp uniform, including the last partial block
    const unsigned row = blockIdx.y * 16 + group;
    unsigned src[2];
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        // All lanes participate in MMA. Only live rows are stored below.
        const unsigned r = min(row + 8 * i, rows - 1);
        src[i] = lhs_period ? r % lhs_period : r;
    }
    float sum[2][2][4] = {};
    if (accumulate) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            if (row + i * 8 >= rows) continue;
            const float *p = out + (size_t)(row + i * 8) * m + col + part * 8;
            #pragma unroll
            for (unsigned u = 0; u < 2; ++u)
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) sum[i][u][j] = p[u * 4 + j];
        }
    }
    for (unsigned b = 0; b < blocks; ++b) {
        int dot[2][2][4] = {};
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned k = b * GROUP + half * 16 + part * 4;
            // A lane loads four adjacent columns from four K rows.
            // Transpose their bytes into four signed column fragments.
            unsigned v[4];
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t)
                v[t] = *reinterpret_cast<const unsigned *>(w + (size_t)(k + t) * m + col + group * 4);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned lo = __byte_perm(v[0], v[1], 0x40 + j * 0x11);
                const unsigned hi = __byte_perm(v[2], v[3], 0x40 + j * 0x11);
                const unsigned rhs = __byte_perm(lo, hi, 0x5410);
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    const unsigned lhs = *reinterpret_cast<const unsigned *>(q + (size_t)src[i] * n + k);
                    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1}, {%2}, {%3}, {%0,%1};"
                        : "+r"(dot[i][0][j]), "+r"(dot[i][1][j]) : "r"(lhs), "r"(rhs));
                }
            }
        }
        // Keep the same group boundaries and FMA order as matmul_i8.
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const float scale = scales[(size_t)src[i] * blocks + b];
            #pragma unroll
            for (unsigned u = 0; u < 2; ++u)
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    sum[i][u][j] = fmaf((float)dot[i][u][j], scale, sum[i][u][j]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (row + i * 8 >= rows) continue;
        #pragma unroll
        for (unsigned u = 0; u < 2; ++u) {
            float *p = out + (size_t)(row + i * 8) * m + col + part * 8 + u * 4;
            *reinterpret_cast<float4 *>(p) = make_float4(
                sum[i][u][0], sum[i][u][1], sum[i][u][2], sum[i][u][3]);
        }
    }
}

#endif

extern "C" __global__ void matmul_i8_mma(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned rows, unsigned n, unsigned m, unsigned blocks, unsigned lhs_period)
{
    mma_i8<false>(q, scales, w, out, rows, n, m, blocks, lhs_period);
}

extern "C" __global__ void matmul_i8_mma_add(
    const signed char *q, const float *scales, const signed char *w, float *out,
    unsigned rows, unsigned n, unsigned m, unsigned blocks, unsigned lhs_period)
{
    mma_i8<true>(q, scales, w, out, rows, n, m, blocks, lhs_period);
}

/// Products of quantized rows and `Q8_0` weights. Each column is a run of
/// 34-byte blocks: a half-precision scale, then 32 values.
extern "C" __global__ void matmul_q8(
    const signed char *q, const float *scales, const unsigned char *w, float *out,
    unsigned int rows, unsigned int n, unsigned int m, unsigned int blocks,
    unsigned int lhs_period)
{
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows || col >= m) {
        return;
    }
    unsigned int lr = lhs_period == 0 ? row : row % lhs_period;
    const signed char *qr = q + (size_t)lr * n;
    const float *sr = scales + (size_t)lr * blocks;
    float acc = 0.0f;
    for (unsigned int b = 0; b < blocks; b++) {
        const unsigned char *blk = w + ((size_t)col * blocks + b) * 34;
        float wscale = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
        const signed char *vals = (const signed char *)(blk + 2);
        unsigned int start = b * GROUP;
        unsigned int end = min(n, start + GROUP);
        int isum = 0;
        for (unsigned int i = start; i < end; i++) {
            isum += (int)qr[i] * (int)vals[i - start];
        }
        acc = fmaf((float)isum * wscale, sr[b], acc);
    }
    out[(size_t)row * m + col] = acc;
}

// Codes and strides match tensor_engine_runtime::dense. Unary operations
// reuse the first input binding and never read the second.
extern "C" __global__ void elementwise_f32(
    const float *a, const float *b, float *out, unsigned int count,
    unsigned int op, unsigned int width, unsigned int aw, unsigned int as,
    unsigned int bw, unsigned int bs)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned int row = i / width, col = i % width;
    float x = a[row * as + col % aw];
    switch (op) {
        case 0: out[i] = x + b[row * bs + col % bw]; break;
        case 1: out[i] = x * b[row * bs + col % bw]; break;
        case 2: out[i] = expf(x); break;
        case 3: out[i] = sqrtf(x); break;
        case 4: out[i] = 1.0f / x; break;
    }
}

// One thread owns each element of the fresh upload. No broadcast.
extern "C" __global__ void binary_upload_f32(
    const float *resident, float *upload, unsigned count, unsigned op, unsigned first)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float a = first ? upload[i] : resident[i];
    float b = first ? resident[i] : upload[i];
    upload[i] = op == 0 ? a + b : a * b;
}

// Codes match expression/epilogue.rs. Keep the same operation order as
// sigmoid(z) = reciprocal(1 + exp(-z)) and SiLU(z) = z * sigmoid(z).
__device__ __forceinline__ float activate_bias(float z, unsigned activation) {
    if (activation == 2) return z * z;
    float sigmoid = 1.f / (1.f + expf(-z));
    return activation == 1 ? z * sigmoid : sigmoid;
}

// Split the dot product across eight warps. A warp reads adjacent
// columns, including when a single token uses the entire vocabulary.
template <typename T, typename X>
__device__ __forceinline__ void vector_product(
    const X *x, const T *w, float *out, unsigned int k, unsigned int n,
    const float *bias = nullptr, unsigned activation = 0)
{
    const unsigned int col = blockIdx.x * 32 + threadIdx.x;
    float sum = 0.0f;
    if (col < n) {
        // Issue independent coalesced weight loads ahead of the FMA chain.
        // Retain the original reduction order, including the final short tile.
        size_t i = threadIdx.y;
        for (; i + 56 < k; i += 64) {
            float weights[8];
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                weights[j] = (float)w[(i + j*8) * n + col];
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                sum = fmaf(x[i + j*8], weights[j], sum);
        }
        for (; i < k; i += 8)
            sum = fmaf(x[i], (float)w[i * n + col], sum);
    }
    __shared__ float sums[8][32];
    sums[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y == 0 && col < n) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) sum += sums[i][threadIdx.x];
        out[col] = bias ? activate_bias(sum + bias[col], activation) : sum;
    }
}

extern "C" __global__ void gemv_bias(
    const float *x, const float *w, const float *bias, float *out,
    unsigned m, unsigned k, unsigned n, unsigned period, unsigned activation)
{
    const unsigned row = blockIdx.y;
    vector_product(x + (size_t)(row % period) * k, w, out + (size_t)row * n,
                   k, n, bias, activation);
}

// A 64x64 output tile. Each thread owns a 4x4 patch with adjacent lanes
// writing adjacent columns. Read each input tile once across the block.
template<typename X, typename W>
__device__ __forceinline__ void dense_tile(
    X x, W w, const float *bias, float *out,
    unsigned m, unsigned k, unsigned n, unsigned period, unsigned activation,
    unsigned transpose = 0, unsigned row_offset = 0)
{
    __shared__ float a[64][17], b[16][64];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const unsigned row = row_offset + blockIdx.y * 64, col = blockIdx.x * 64;
    float sums[4][4] = {};
    for (unsigned base = 0; base < k; base += 16) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned r = row + ty + 16*i;
            unsigned c = col + tx + 16*i;
            // Read consecutive physical columns. Swap axes only when
            // staging a transposed panel, leaving the inner loop unchanged.
            if (transpose & 1) {
                r = row + tx + 16*i;
                a[tx + 16*i][ty] = r < m && base + ty < k
                    ? x[(size_t)(base + ty) * m + r] : 0.f;
            } else {
                a[ty + 16*i][tx] = r < m && base + tx < k
                    ? x[(size_t)(r % period) * k + base + tx] : 0.f;
            }
            if (transpose & 2) {
                c = col + ty + 16*i;
                b[tx][ty + 16*i] = c < n && base + tx < k
                    ? w[(size_t)c * k + base + tx] : 0.f;
            } else {
                b[ty][tx + 16*i] = c < n && base + ty < k
                    ? w[(size_t)(base + ty) * n + c] : 0.f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned t = 0; t < 16; ++t) {
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    sums[i][j] = fmaf(a[ty + 16*i][t], b[t][tx + 16*j], sums[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned c = col + tx + 16*j;
        if (c >= n) continue;
        const float offset = bias ? bias[c] : 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned r = row + ty + 16*i;
            if (r < m) out[(size_t)r * n + c] = bias
                ? activate_bias(sums[i][j] + offset, activation) : sums[i][j];
        }
    }
}

extern "C" __global__ void gemm_bias(
    const float *x, const float *w, const float *bias, float *out,
    unsigned m, unsigned k, unsigned n, unsigned period, unsigned activation)
{
    dense_tile(x, w, bias, out, m, k, n, period, activation);
}

// Convert directly from the byte input into registers or the shared tile.
extern "C" __global__ void gemm_u8_f32(
    const unsigned char *x, const float *w, float *out,
    unsigned m, unsigned k, unsigned n, unsigned period)
{
    dense_tile(x, w, nullptr, out, m, k, n, period, 0);
}

extern "C" __global__ void gemv_u8_f32(
    const unsigned char *x, const float *w, float *out,
    unsigned m, unsigned k, unsigned n, unsigned period)
{
    const unsigned row = blockIdx.y;
    vector_product(x + (size_t)(row % period) * k, w, out + (size_t)row * n, k, n);
}

extern "C" __global__ void gemv_f32(
    const float *x, const float *w, float *out, unsigned int k, unsigned int n)
{
    vector_product(x, w, out, k, n);
}

#ifndef __HIP_PLATFORM_AMD__
// One 128-thread block owns both the sorted request list and its inverse.
// Process 4096 block IDs per page. A sparse bank can skip empty pages, and
// even a very large bank needs no scratch proportional to its extent.
extern "C" __global__ void compact_indices(
    const unsigned *ids, unsigned *requests, unsigned *ranks,
    unsigned count, unsigned blocks)
{
    __shared__ unsigned bits[128], prefix[128], ends[4], next_page;
    const unsigned t = threadIdx.x, warp = t / 32, lane = t % 32;
    unsigned page = 0, total = 0;
    for (;;) {
        bits[t] = 0;
        if (!t) next_page = ~0u;
        __syncthreads();

        bool invalid = false;
        unsigned next = ~0u;
        for (size_t i = t; i < count; i += 128) {
            const unsigned id = ids[i], p = id >> 12;
            invalid |= id >= blocks;
            if (p == page) atomicOr(bits + ((id >> 5) & 127), 1u << (id & 31));
            if (p > page && p < next) next = p;
        }
        if (next != ~0u) atomicMin(&next_page, next);
        if (__syncthreads_or(invalid)) {
            // A nonempty valid selection always produces at least one ID.
            if (!t) requests[0] = 0;
            return;
        }

        unsigned mask = bits[t], sum = __popc(mask);
        for (unsigned d = 1; d < 32; d *= 2) {
            unsigned prev = __shfl_up_sync(~0u, sum, d);
            if (lane >= d) sum += prev;
        }
        if (lane == 31) ends[warp] = sum;
        __syncthreads();
        unsigned rank = total + sum - __popc(mask);
        for (unsigned w = 0; w < warp; ++w) rank += ends[w];
        prefix[t] = rank;
        while (mask) {
            const unsigned bit = __ffs(mask) - 1;
            requests[1ull + rank++] = (page << 12) + 32 * t + bit;
            mask &= mask - 1;
        }
        __syncthreads();
        for (size_t i = t; i < count; i += 128) {
            const unsigned id = ids[i], word = (id >> 5) & 127;
            if ((id >> 12) == page) {
                const unsigned lower = (1u << (id & 31)) - 1;
                ranks[i] = prefix[word] + __popc(bits[word] & lower);
            }
        }
        total += ends[0] + ends[1] + ends[2] + ends[3];
        page = next_page;
        if (page == ~0u) break;
        // All readers must finish before the next page clears the bitmap.
        __syncthreads();
    }
    if (!t) requests[0] = total;
}

// Reserve one span per matching warp. The order of spans is immaterial:
// every packed row keeps its original position through the product.
extern "C" __global__ void window_positions(
    const unsigned *ranks, unsigned *list, unsigned rows,
    unsigned first, unsigned end)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31;
    const bool keep = row < rows && ranks[row] >= first && ranks[row] < end;
    const unsigned mask = __ballot_sync(~0u, keep);
    if (!mask) return;
    unsigned base = 0;
    if (lane == 0) base = atomicAdd(list, __popc(mask));
    base = __shfl_sync(~0u, base, 0);
    if (keep) list[1ull + base + __popc(mask & ((1u << lane) - 1))] = row;
}

extern "C" __global__ void pack_rows(
    const unsigned *x, const unsigned *ranks, const unsigned *list,
    unsigned *packed, unsigned *local, unsigned *positions,
    unsigned count, unsigned first, size_t width)
{
    const unsigned lane = threadIdx.x & 31;
    for (size_t i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         i < count; i += gridDim.x * (blockDim.x / 32)) {
        const size_t row = list[1 + i];
        if (!lane) {
            positions[i] = (unsigned)row;
            local[i] = ranks[row] - first;
        }
        for (size_t j = lane; j < width; j += 32)
            packed[i * width + j] = x[row * width + j];
    }
}

extern "C" __global__ void scatter_rows(
    unsigned *out, const unsigned *positions, const unsigned *values,
    unsigned count, size_t rows, size_t width)
{
    const unsigned lane = threadIdx.x & 31;
    for (size_t i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         i < count; i += gridDim.x * (blockDim.x / 32)) {
        const size_t row = positions[i];
        if (row >= rows) continue;
        for (size_t j = lane; j < width; j += 32)
            atomicExch(out + row * width + j, values[i * width + j]);
    }
}

// One block protects all requested hits before assigning any victim. Only
// the two counts and (missing key, physical slot) pairs leave the GPU.
extern "C" __global__ void lookup_blocks(
    const unsigned *ids, const unsigned *keys, unsigned *used,
    unsigned *requests, unsigned *ranks, unsigned count,
    unsigned blocks, unsigned capacity, unsigned hand)
{
    __shared__ unsigned next, key, slot, distinct;
    const unsigned t = threadIdx.x;
    for (size_t s = t; s < capacity; s += blockDim.x) used[s] = 0;
    if (!t) {
        next = blocks;
        distinct = 0;
    }
    __syncthreads();

    bool invalid = false;
    unsigned first = blocks;
    for (size_t i = t; i < count; i += blockDim.x) {
        const unsigned id = ids[i];
        invalid |= id >= blocks;
        unsigned s = 0;
        while (s < capacity && keys[s] != id) ++s;
        ranks[i] = s;
        if (s < capacity) atomicExch(used + s, 1u);
        else first = min(first, ids[i]);
    }
    if (first < blocks) atomicMin(&next, first);
    if (__syncthreads_or(invalid)) {
        if (!t) requests[0] = requests[1] = 0;
        return;
    }

    unsigned hits = 0;
    for (size_t s = t; s < capacity; s += blockDim.x) hits += used[s];
    if (hits) atomicAdd(&distinct, hits);
    __syncthreads();
    unsigned misses = 0;
    for (;;) {
        if (!t) {
            if (next == blocks) {
                requests[0] = distinct;
                requests[1] = misses;
                slot = capacity;
            } else if (distinct == capacity) {
                requests[0] = 0;
                requests[1] = 1; // request exceeds cache capacity
                slot = capacity;
            } else {
                while (used[hand]) hand = (hand + 1 == capacity) ? 0 : hand + 1;
                slot = hand;
                used[hand] = 1;
                ++distinct;
                key = next;
                requests[2ull + 2ull * misses] = key;
                requests[3ull + 2ull * misses] = slot;
                next = blocks;
            }
        }
        __syncthreads();
        if (slot == capacity) return;
        // Resolve all duplicates in parallel, then choose the lowest remaining
        // missing ID to coalesce adjacent block writes. A warm request bypasses this scan.
        first = blocks;
        for (size_t i = t; i < count; i += blockDim.x) {
            if (ranks[i] != capacity) continue;
            if (ids[i] == key) ranks[i] = slot;
            else first = min(first, ids[i]);
        }
        if (first < blocks) atomicMin(&next, first);
        ++misses;
        __syncthreads();
    }
}
#endif

// Each block computes 32 adjacent output columns for one (token, choice).
// Eight warps split the reduction, keeping consecutive matrix loads coalesced.
extern "C" __global__ void selected_matmul_f32(
    const float *lhs, const float *bank, const float *index_bits, float *out,
    unsigned int *invalid, unsigned int matrices, unsigned int choices,
    unsigned int k, unsigned int n, unsigned int broadcast)
{
    const unsigned int pair = blockIdx.y;
    const unsigned int matrix = __float_as_uint(index_bits[pair]);
    if (matrix >= matrices) {
        if (threadIdx.x == 0 && threadIdx.y == 0) atomicExch(invalid, 1u);
        return;
    }
    const float *x = lhs + (size_t)(broadcast ? pair / choices : pair) * k;
    const float *w = bank + (size_t)matrix * k * n;
    vector_product(x, w, out + (size_t)pair * n, k, n);
}

extern "C" __global__ void grouped_rows_f32(
    const float *x, const float *bank, const unsigned *ids, float *out,
    unsigned *invalid, unsigned matrices, unsigned choices, unsigned k,
    unsigned n, unsigned broadcast, unsigned pairs)
{
    const unsigned tid = threadIdx.x, tile = blockIdx.x;
    const unsigned pair = blockIdx.y, first = pair & ~31u;
    const unsigned lane = tid % 32;
    const bool vector = blockDim.x == 128;
    const unsigned stripe = vector ? tid / 16 : tid / 32;
    const unsigned col = vector ? tile * 64 + (tid % 16) * 4 : tile * 32 + lane;
    const unsigned group = ids[pair];
    if (group >= matrices) {
        if (tid == 0) atomicExch(invalid, 1u);
        if (stripe == 0 && col < n) {
            float *dst = out + size_t(pair) * n + col;
            if (vector) *reinterpret_cast<float4 *>(dst) = make_float4(0,0,0,0);
            else *dst = 0;
        }
        return;
    }

    // A popular matrix can own the entire window. Give every fourth
    // occurrence its own block instead of serializing them in one block.
    // All warps in the block see the same 32 route IDs and elect the
    // same leader. A 64-lane wave repeats the window in its upper half.
    const bool match = first + lane < pairs && ids[first + lane] == group;
#ifdef __HIP_PLATFORM_AMD__
    unsigned mask = unsigned(__ballot(match));
#else
    unsigned mask = __ballot_sync(0xffffffffu, match);
#endif
    const unsigned before = (1u << (pair % 32)) - 1;
    if (__popc(mask & before) % 4) return;
    mask &= ~before;
    const unsigned rows = min(4u, unsigned(__popc(mask)));
    unsigned ranks[4];
    size_t base[4];
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned rank = mask ? first + __ffs(mask) - 1 : pair;
        ranks[r] = rank;
        base[r] = size_t(broadcast ? rank / choices : rank) * k;
        mask &= mask - 1;
    }
    // Same eight reduction stripes and output order as the scalar tile.
    // A half warp reads 64 adjacent weights. Each input load now feeds
    // four FMAs and each vector of weights serves up to four routes.
    if (vector) {
        float4 acc[4] = {};
        if (col < n) {
            const float *w = bank + size_t(group) * k * n + col;
            #pragma unroll 2
            for (size_t j = stripe; j < k; j += 8) {
                const float4 v = *reinterpret_cast<const float4 *>(w + j*n);
                #pragma unroll
                for (unsigned r = 0; r < 4; ++r) {
                    const float a = x[base[r] + j];
                    acc[r].x += a * v.x;
                    acc[r].y += a * v.y;
                    acc[r].z += a * v.z;
                    acc[r].w += a * v.w;
                }
            }
        }
        __shared__ float4 parts[4][128];
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) parts[r][tid] = acc[r];
        __syncthreads();
        if (stripe < rows && col < n) {
            float4 sum = parts[stripe][tid % 16];
            #pragma unroll
            for (unsigned i = 1; i < 8; ++i) {
                const float4 v = parts[stripe][tid % 16 + 16*i];
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            *reinterpret_cast<float4 *>(out + size_t(ranks[stripe])*n + col) = sum;
        }
        return;
    }
    float sums[4] = {};
    if (col < n) {
        #pragma unroll 4
        for (size_t j = stripe; j < k; j += 8) {
            float weight = bank[(size_t(group)*k+j)*n+col];
            #pragma unroll
            for (unsigned r=0; r<4; ++r) sums[r] += x[base[r]+j] * weight;
        }
    }
    __shared__ float partials[4][256];
    #pragma unroll
    for (unsigned r=0; r<4; ++r) partials[r][tid] = sums[r];
    __syncthreads();
    if (stripe < rows && col < n) {
        float sum = partials[stripe][lane];
        #pragma unroll
        for (unsigned i=1; i<8; ++i) sum += partials[stripe][lane+32*i];
        out[size_t(ranks[stripe])*n+col] = sum;
    }
}

// Kernels for tensors of any layout. The Rust side is in src/strided.rs.

#define AXES 8

/// An iteration space, outermost axis first, with the step of each operand
/// along each axis. Offsets and steps count elements.
struct Strided {
    unsigned long long a_start, b_start, out_start;
    unsigned int count, axes, op;
    unsigned int dims[AXES], a[AXES], b[AXES], out[AXES];
};

__device__ __forceinline__ void locate(
    const Strided &s, unsigned int i, size_t &a, size_t &b, size_t &out)
{
    a = s.a_start;
    b = s.b_start;
    out = s.out_start;
    for (int axis = (int)s.axes - 1; axis >= 0; axis--) {
        const unsigned int position = i % s.dims[axis];
        i /= s.dims[axis];
        a += (size_t)position * s.a[axis];
        b += (size_t)position * s.b[axis];
        out += (size_t)position * s.out[axis];
    }
}

#include "wide.h"

/// The operations with codes from 7, for `strided_map` and expressions.
template<class T>
__device__ __forceinline__ T more_elementwise(unsigned int op, T x, T y)
{
    switch (op) {
        case 7: return fmax(x, y);
        case 8: return fmin(x, y);
        case 9: return x < y ? 1.0f : 0.0f;
        case 10: return x == y ? 1.0f : 0.0f;
        case 11: return y == 0.0f ? -0.0f : x;
        default: return fabs(x);
    }
}

/// Writes an integer to an element of the type `to`. `v` has its bits, and is
/// the integer itself unless it is negative.
__device__ __forceinline__ void store_integer(
    unsigned int to, unsigned long long v, bool negative, void *out, size_t z)
{
    const long long s = (long long)v;
    switch (to) {
        case 0: ((float *)out)[z] = negative ? (float)s : (float)v; break;
        case 1: ((unsigned int *)out)[z] = negative ? 0u : (unsigned int)min(v, 0xffffffffull); break;
        case 2: ((signed char *)out)[z] = (signed char)(negative ? max(s, -128ll) : (long long)min(v, 127ull)); break;
        case 3: ((unsigned char *)out)[z] = negative ? 0 : (unsigned char)min(v, 255ull); break;
        case 4: ((double *)out)[z] = negative ? (double)s : (double)v; break;
        case 5: ((short *)out)[z] = (short)(negative ? max(s, -32768ll) : (long long)min(v, 32767ull)); break;
        case 6: ((int *)out)[z] = (int)(negative ? max(s, -2147483648ll) : (long long)min(v, 2147483647ull)); break;
        case 7: ((long long *)out)[z] = negative ? s : (long long)min(v, 0x7fffffffffffffffull); break;
        case 8: ((unsigned short *)out)[z] = negative ? 0 : (unsigned short)min(v, 65535ull); break;
        default: ((unsigned long long *)out)[z] = negative ? 0 : v; break;
    }
}

/// Like `convert`, if one of the types has a number from 5 on.
__device__ __forceinline__ void convert_integer(
    unsigned int from, unsigned int to, const void *a, size_t x, void *out, size_t z)
{
    if (from == 0 || from == 4) {
        const double v = from == 0 ? (double)((const float *)a)[x] : ((const double *)a)[x];
        const bool negative = v <= -1.0;
        // Both comparisons are false for NaN.
        const unsigned long long bits = negative
            ? (v <= -0x1p63 ? 1ull << 63 : (unsigned long long)(long long)v)
            : (v >= 0x1p64 ? ~0ull : v > 0.0 ? (unsigned long long)v : 0ull);
        store_integer(to, bits, negative, out, z);
        return;
    }
    long long v = 0;
    switch (from) {
        case 1: v = ((const unsigned int *)a)[x]; break;
        case 2: v = ((const signed char *)a)[x]; break;
        case 3: v = ((const unsigned char *)a)[x]; break;
        case 5: v = ((const short *)a)[x]; break;
        case 6: v = ((const int *)a)[x]; break;
        case 7: v = ((const long long *)a)[x]; break;
        case 8: v = ((const unsigned short *)a)[x]; break;
        default: v = (long long)((const unsigned long long *)a)[x]; break;
    }
    store_integer(to, (unsigned long long)v, v < 0 && from != 9, out, z);
}

/// Float32, UInt32, Int8, UInt8 and Float64 have the numbers 0 to 4, and Int16,
/// Int32, Int64, UInt16 and UInt64 the numbers 5 to 9. The hexadecimal digits of
/// `op` are the types of `a` and `out`. Integers saturate, and NaN becomes 0.
__device__ __forceinline__ void convert(
    unsigned int op, const void *a, size_t x, void *out, size_t z)
{
    const unsigned int from = op >> 4 & 15, to = op & 15;
    if (from > 4 || to > 4) {
        convert_integer(from, to, a, x, out, z);
        return;
    }
    if (from == 4) {
        const double v = ((const double *)a)[x];
        const double number = isnan(v) ? 0.0 : v;
        switch (to) {
            case 0: ((float *)out)[z] = (float)v; break;
            case 1: ((unsigned *)out)[z] = (unsigned)fmin(fmax(number, 0.), 4294967295.); break;
            case 2: ((signed char *)out)[z] = (signed char)fmin(fmax(number, -128.), 127.); break;
            case 3: ((unsigned char *)out)[z] = (unsigned char)fmin(fmax(number, 0.), 255.); break;
            case 4: ((double *)out)[z] = v; break;
        }
        return;
    }
    if (from == 0) {
        const float v = ((const float *)a)[x];
        switch (to) {
            case 4: ((double *)out)[z] = v; break;
            case 0: ((float *)out)[z] = v; break;
            case 1: ((unsigned int *)out)[z] = __float2uint_rz(v); break;
            // The conversion to int saturates and makes NaN 0.
            case 2: ((signed char *)out)[z] = (signed char)min(max(__float2int_rz(v), -128), 127); break;
            default: ((unsigned char *)out)[z] = (unsigned char)min(max(__float2int_rz(v), 0), 255); break;
        }
        return;
    }
    const long long v = from == 1 ? (long long)((const unsigned int *)a)[x]
        : from == 2 ? (long long)((const signed char *)a)[x]
        : (long long)((const unsigned char *)a)[x];
    switch (to) {
        case 4: ((double *)out)[z] = (double)v; break;
        case 0: ((float *)out)[z] = from == 1 ? (float)(unsigned int)v : (float)(int)v; break;
        case 1: ((unsigned int *)out)[z] = v < 0 ? 0 : (unsigned int)v; break;
        case 2: ((signed char *)out)[z] = (signed char)(v > 127 ? 127 : v); break;
        default: ((unsigned char *)out)[z] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : v); break;
    }
}

// Codes 0 to 4 match elementwise_f32. 5 copies one word of type T, and 14, 15
// and 16 copy 8, 16 and 64 bits. Codes from 256 convert.
template<class T>
__device__ __forceinline__ void map_elements(
    const T *a, const T *b, T *out, Strided s)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count) return;
    size_t x, y, z;
    locate(s, i, x, y, z);
    switch (s.op) {
        case 0: out[z] = a[x] + b[y]; break;
        case 1: out[z] = a[x] * b[y]; break;
        case 2: out[z] = exp(a[x]); break;
        case 3: out[z] = sqrt(a[x]); break;
        case 4: out[z] = T(1) / a[x]; break;
        case 5: out[z] = a[x]; break;
        case 12: out[z] = fabs(a[x]); break;
        case 14: ((unsigned char *)out)[z] = ((const unsigned char *)a)[x]; break;
        case 15: ((unsigned short *)out)[z] = ((const unsigned short *)a)[x]; break;
        case 16: ((unsigned long long *)out)[z] = ((const unsigned long long *)a)[x]; break;
        default:
            if (s.op >= 256) convert(s.op, a, x, out, z);
            else out[z] = more_elementwise(s.op, a[x], b[y]);
            break;
    }
}

extern "C" __global__ void strided_map(const float *a, const float *b, float *out, Strided s)
{
    map_elements(a, b, out, s);
}

extern "C" __global__ void strided_map_f64(const double *a, const double *b, double *out, Strided s)
{
    map_elements(a, b, out, s);
}

/// The matrices of a product. Without `chosen`, they are at the positions that
/// `Strided` gives. Otherwise those are positions in `chosen`, which has the
/// number of each matrix.
struct Bank {
    const unsigned int *chosen;
    unsigned int *invalid;
    unsigned long long start;
    unsigned int matrices;
};

/// Turns the position of an index into that of the matrix. False if there is no
/// such matrix.
__device__ __forceinline__ bool find_matrix(
    const Bank &bank, size_t &y, unsigned int k, unsigned int m)
{
    if (!bank.chosen) return true;
    const unsigned int matrix = bank.chosen[y];
    if (matrix >= bank.matrices) {
        atomicExch(bank.invalid, 1u);
        return false;
    }
    y = bank.start + (size_t)matrix * k * m;
    return true;
}

/// Products of the matrices that `s` visits, `[rows, k] x [k, m]` each.
template <typename F, typename T>
__device__ __forceinline__ void multiply_strided(
    const F *a, const T *b, F *out, const Strided &s, const Bank &bank,
    unsigned int rows, unsigned int k, unsigned int m)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count * rows * m) return;
    size_t x, y, z;
    locate(s, i / (rows * m), x, y, z);
    if (!find_matrix(bank, y, k, m)) return;
    x += (size_t)(i / m % rows) * k;
    y += i % m;
    F sum = 0;
    for (unsigned int j = 0; j < k; j++) sum = fma(a[x + j], (F)b[y + (size_t)j * m], sum);
    out[i] = sum;
}

extern "C" __global__ void strided_matmul(
    const float *a, const float *b, float *out, Strided s,
    unsigned int rows, unsigned int k, unsigned int m)
{
    multiply_strided(a, b, out, s, Bank{}, rows, k, m);
}

// Storage codes match Encoding. Decode by bits to preserve signed zero,
// subnormals and NaN payloads even on devices with flush-to-zero enabled.
__device__ __forceinline__ unsigned expand_half_bits(unsigned h, unsigned encoding)
{
    if (encoding == 3) return h << 16; // BFloat16
    const unsigned sign = (h & 0x8000u) << 16;
    const unsigned exponent = (h >> 10) & 31;
    const unsigned fraction = h & 1023;
    if (exponent == 0) return sign | __float_as_uint(float(fraction) * (1.f / 16777216.f));
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    return sign | (e << 23) | (fraction << 13);
}

extern "C" __global__ void decode_half_storage(
    const unsigned short *input, unsigned *out, unsigned count, unsigned stored,
    unsigned encoding)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = expand_half_bits(input[i % stored], encoding);
}

// Read one dense operand in its physical format when staging a shared
// memory panel. The tile and the accumulation stay in Float32.
struct StoragePanel {
    const void *data;
    size_t start;
    unsigned encoding;

    __device__ __forceinline__ float operator[](size_t offset) const {
        const size_t i = start + offset;
        if (!encoding) return static_cast<const float *>(data)[i];
        const unsigned short h = static_cast<const unsigned short *>(data)[i];
#ifndef __HIP_PLATFORM_AMD__
        if (encoding == 2) {
            float value;
            asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(h));
            return value;
        }
#endif
        return __uint_as_float(expand_half_bits(h, encoding));
    }
};

extern "C" __global__ void matmul_half_storage(
    const void *a, const void *b, float *out, Strided s,
    unsigned rows, unsigned k, unsigned m, unsigned lhs, unsigned rhs)
{
    for (unsigned batch = blockIdx.z; batch < s.count; batch += gridDim.z) {
        size_t x, y, z;
        locate(s, batch, x, y, z);
        for (unsigned offset = 0; offset < rows; offset += gridDim.y * 64)
            dense_tile(StoragePanel{a, x, lhs}, StoragePanel{b, y, rhs}, nullptr,
                       out + (size_t)batch * rows * m, rows, k, m, rows, 0, 0, offset);
    }
}

// A transpose changes only the two inner strides of a dense matrix.
// Used for small batches and on devices without a BLAS handle.
extern "C" __global__ void transposed_f32(
    const float *a, const float *b, float *out, Strided s,
    unsigned rows, unsigned k, unsigned m, unsigned flags)
{
    for (unsigned batch = blockIdx.z; batch < s.count; batch += gridDim.z) {
        size_t x, y, z;
        locate(s, batch, x, y, z);
        for (unsigned offset = 0; offset < rows; offset += gridDim.y * 64)
            dense_tile(a + x, b + y, nullptr, out + (size_t)batch * rows * m,
                       rows, k, m, rows, 0, flags, offset);
    }
}

extern "C" __global__ void strided_matmul_f64(
    const double *a, const double *b, double *out, Strided s,
    unsigned int rows, unsigned int k, unsigned int m)
{
    multiply_strided(a, b, out, s, Bank{}, rows, k, m);
}

// The products with Int8 matrices convert the elements of `b`, and do not
// round those of `a`.
extern "C" __global__ void strided_matmul_8(
    const float *a, const signed char *b, float *out, Strided s, Bank bank,
    unsigned int rows, unsigned int k, unsigned int m)
{
    multiply_strided(a, b, out, s, bank, rows, k, m);
}

/// For one row. A block computes 32 columns of the matrix `blockIdx.y`.
extern "C" __global__ void strided_gemv_8(
    const float *a, const signed char *b, float *out, Strided s, Bank bank,
    unsigned int k, unsigned int m)
{
    size_t x, y, z;
    locate(s, blockIdx.y, x, y, z);
    if (!find_matrix(bank, y, k, m)) return;
    vector_product(a + x, b + y, out + (size_t)blockIdx.y * m, k, m);
}

#define TILE_ROWS 64
#define TILE_DEPTH 32

/// For several rows. A block of 8 warps computes 64 rows and 32 columns of the
/// matrix `blockIdx.z`, so that it converts an element of `b` once for all of
/// these rows.
extern "C" __global__ void tiled_matmul_8(
    const float *a, const signed char *b, float *out, Strided s, Bank bank,
    unsigned int rows, unsigned int k, unsigned int m)
{
    __shared__ float left[TILE_ROWS][TILE_DEPTH], right[TILE_DEPTH][32];
    const unsigned int lane = threadIdx.x, warp = threadIdx.y;
    const unsigned int top = blockIdx.y * TILE_ROWS, col = blockIdx.x * 32 + lane;
    const unsigned int height = min(rows - top, (unsigned int)TILE_ROWS);
    size_t x, y, z;
    locate(s, blockIdx.z, x, y, z);
    if (!find_matrix(bank, y, k, m)) return;
    a += x + (size_t)top * k;
    b += y;
    float sums[TILE_ROWS / 8] = {};
    for (unsigned int first = 0; first < k; first += TILE_DEPTH) {
        // Elements outside of the operands are zero or belong to no output.
        for (unsigned int i = warp; i < TILE_DEPTH; i += 8)
            right[i][lane] = first + i < k && col < m ? (float)b[(size_t)(first + i) * m + col] : 0.0f;
        for (unsigned int i = warp; i < height; i += 8)
            left[i][lane] = first + lane < k ? a[(size_t)i * k + first + lane] : 0.0f;
        __syncthreads();
        const unsigned int depth = min(k - first, (unsigned int)TILE_DEPTH);
        if (warp * (TILE_ROWS / 8) < height) {
            for (unsigned int i = 0; i < depth; i++) {
                const float weight = right[i][lane];
                #pragma unroll
                for (unsigned int j = 0; j < TILE_ROWS / 8; j++)
                    sums[j] = fmaf(left[warp * (TILE_ROWS / 8) + j][i], weight, sums[j]);
            }
        }
        __syncthreads();
    }
    out += ((size_t)blockIdx.z * rows + top) * m + col;
    for (unsigned int j = 0; j < TILE_ROWS / 8; j++) {
        const unsigned int row = warp * (TILE_ROWS / 8) + j;
        if (row < height && col < m) out[(size_t)row * m] = sums[j];
    }
}

// One thread owns each destination. Matching updates are applied in source
// order, even on collisions. Invalid indices never match a destination.
struct ScatterParams {
    unsigned count, len, inner, selected, x_step, index_step, update_step, add, row_size;
};

extern "C" __global__ void scatter_f32(
    const float *x, const unsigned *indices, const float *updates, float *out,
    ScatterParams p)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.count) return;
    const size_t row = i / p.row_size;
    const unsigned offset = i % p.row_size;
    const unsigned position = offset / p.inner;
    const unsigned dest = position % p.len;
    const size_t outer = position / p.len;
    const size_t first = row * p.update_step + outer * p.selected * p.inner + offset % p.inner;
    float value = x[row * p.x_step + offset];
    for (unsigned j = 0; j < p.selected; ++j) {
        if (indices[row * p.index_step + j] == dest) {
            const float v = updates[first + (size_t)j * p.inner];
            value = p.add ? value + v : v;
        }
    }
    out[i] = value;
}

template <typename T>
__device__ __forceinline__ void gather_positions(
    const T *x, const unsigned int *indices, T *out, unsigned int *invalid,
    unsigned int count, unsigned int outer, unsigned int len, unsigned int inner,
    unsigned int selected, unsigned int x_step, unsigned int index_step)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned int position = i / inner, group = position / selected;
    const unsigned int row = group / outer;
    const unsigned int index = indices[(size_t)row * index_step + position % selected];
    if (index >= len) {
        // A dependent graph may run before the deferred error is checked.
        out[i] = 0;
        atomicExch(invalid, 1u);
        return;
    }
    out[i] = x[(size_t)row * x_step + ((size_t)(group % outer) * len + index) * inner + i % inner];
}

extern "C" __global__ void gather_32(
    const unsigned int *x, const unsigned int *indices, unsigned int *out, unsigned int *invalid,
    unsigned int count, unsigned int outer, unsigned int len, unsigned int inner,
    unsigned int selected, unsigned int x_step, unsigned int index_step)
{
    gather_positions(x, indices, out, invalid, count, outer, len, inner, selected, x_step, index_step);
}

extern "C" __global__ void gather_64(
    const unsigned long long *x, const unsigned int *indices, unsigned long long *out, unsigned int *invalid,
    unsigned int count, unsigned int outer, unsigned int len, unsigned int inner,
    unsigned int selected, unsigned int x_step, unsigned int index_step)
{
    gather_positions(x, indices, out, invalid, count, outer, len, inner, selected, x_step, index_step);
}

extern "C" __global__ void gather_16(
    const unsigned short *x, const unsigned int *indices, unsigned short *out, unsigned int *invalid,
    unsigned int count, unsigned int outer, unsigned int len, unsigned int inner,
    unsigned int selected, unsigned int x_step, unsigned int index_step)
{
    gather_positions(x, indices, out, invalid, count, outer, len, inner, selected, x_step, index_step);
}

extern "C" __global__ void gather_8(
    const unsigned char *x, const unsigned int *indices, unsigned char *out, unsigned int *invalid,
    unsigned int count, unsigned int outer, unsigned int len, unsigned int inner,
    unsigned int selected, unsigned int x_step, unsigned int index_step)
{
    gather_positions(x, indices, out, invalid, count, outer, len, inner, selected, x_step, index_step);
}

/// Adds along one axis in order, in one thread for each result.
extern "C" __global__ void ordered_group_sum(
    const float *x, float *out, unsigned int count, unsigned int len, unsigned int inner)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x += (size_t)(i / inner) * len * inner + i % inner;
    float sum = 0.0f;
    for (unsigned int j = 0; j < len; j++) sum += x[(size_t)j * inner];
    out[i] = sum;
}

/// Adds along one axis in order, in one thread for each result.
extern "C" __global__ void reduce_sum(
    const float *x, float *out, unsigned int count, unsigned int len, unsigned int inner)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x += (size_t)(i / inner) * len * inner + i % inner;
    double sum = 0.0f;
    for (unsigned int j = 0; j < len; j++) sum += x[(size_t)j * inner];
    out[i] = sum;
}

/// Adds `value(j)` for the `j` of one of `parts` equal parts of `0..len`, in a
/// tree, with a whole block of 256 threads. Every thread returns the sum.
template <typename Acc = float, typename Value>
__device__ __forceinline__ Acc block_sum(
    unsigned int len, unsigned int parts, unsigned int part, Value value)
{
    __shared__ Acc sums[256];
    const unsigned int t = threadIdx.x;
    const unsigned int from = (unsigned long long)len * part / parts;
    const unsigned int to = (unsigned long long)len * (part + 1) / parts;
    Acc sum = 0;
    for (unsigned int j = t; j < to - from; j += 256) sum += value(from + j);
    sums[t] = sum;
    __syncthreads();
    for (unsigned int half = 128; half > 0; half /= 2) {
        if (t < half) sums[t] += sums[t + half];
        __syncthreads();
    }
    return sums[0];
}

// One block normalizes one line. Preserve the expression path's Float32
// square, double accumulation and Float32 rounding before the scale.
extern "C" __global__ void expression_rms_norm(
    const float *x, const float *w, float *out, unsigned width, unsigned lines,
    unsigned weights, unsigned x_stride, unsigned w_stride, float scale, float epsilon)
{
#ifdef __HIP_PLATFORM_AMD__
    #pragma clang fp contract(off)
#endif
    const unsigned row = blockIdx.x / lines, line = blockIdx.x % lines;
    x += (row * x_stride + line) * width;
    w += (row * w_stride + line % weights) * width;
    out += blockIdx.x * width;
    const double sum = block_sum<double>(width, 1, 0,
        [=](unsigned j) { return x[j] * x[j]; });
    // The source graph rounds the product before adding epsilon.
#ifdef __HIP_PLATFORM_AMD__
    const float mean = (float)sum * scale;
#else
    const float mean = __fmul_rn((float)sum, scale);
#endif
    const float inv = 1.0f / sqrtf(mean + epsilon);
    for (unsigned j = threadIdx.x; j < width; j += 256)
        out[j] = (x[j] * inv) * w[j];
}

__device__ __forceinline__ double sum_line_warp(const float *x, unsigned len, unsigned inner)
{
    const unsigned lane = threadIdx.x % 32;
    double sum = 0.0f;
    for (unsigned int j = lane; j < len; j += 32) sum += x[(size_t)j * inner];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}

/// `reduce_sum` with a warp for each result.
extern "C" __global__ void warp_reduce_sum(
    const float *x, float *out, unsigned int count, unsigned int len, unsigned int inner)
{
    const unsigned int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= count) return;
    x += (size_t)(i / inner) * len * inner + i % inner;
    const double sum = sum_line_warp(x, len, inner);
    if (lane == 0) out[i] = sum;
}

/// `reduce_sum` with `parts` blocks for each result. Each writes its own sum.
extern "C" __global__ void block_reduce_sum(
    const float *x, float *out, unsigned int len, unsigned int inner, unsigned int parts)
{
    const unsigned int i = blockIdx.x / parts;
    x += (size_t)(i / inner) * len * inner + i % inner;
    const double sum = block_sum<double>(len, parts, blockIdx.x % parts,
        [=](unsigned int j) { return x[(size_t)j * inner]; });
    if (threadIdx.x == 0) {
        if (parts == 1) out[i] = sum;
        else ((double *)out)[blockIdx.x] = sum;
    }
}

extern "C" __global__ void join_reduce_sum(const double *x, float *out, unsigned parts) {
    const double sum = block_sum<double>(parts, 1, 0,
        [=](unsigned j) { return x[blockIdx.x*parts+j]; });
    if (!threadIdx.x) out[blockIdx.x] = sum;
}

/// The codes of `Call::Reduce` and `Call::Cumulative`.
template<class T>
__device__ __forceinline__ T combine(unsigned int op, T a, T b)
{
    return op == 0 ? fmax(a, b) : op == 1 ? fmin(a, b) : op == 2 ? a * b : a + b;
}

/// Changes nothing in `combine`: of NaN and a number, the number is the result.
__device__ __forceinline__ float neutral(unsigned int op)
{
    return op == 2 ? 1.0f : op == 3 ? 0.0f : NAN;
}

/// Combines along one axis, in one thread for each result.
extern "C" __global__ void reduce_in_threads(
    const float *x, float *out, unsigned int count, unsigned int len, unsigned int inner, unsigned int op)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x += (size_t)(i / inner) * len * inner + i % inner;
    float value = neutral(op);
    for (unsigned int j = 0; j < len; j++) value = combine(op, value, x[(size_t)j * inner]);
    out[i] = value;
}

/// With a block of 256 threads for each result.
template<class T>
__device__ __forceinline__ void reduce_in_blocks_impl(
    const T *x, T *out, unsigned int len, unsigned int inner, unsigned int op,
    bool positioned = false)
{
    __shared__ T shared[256];
    const unsigned int i = blockIdx.x, t = threadIdx.x;
    if (!positioned) x += (size_t)(i / inner) * len * inner + i % inner;
    T value = neutral(op);
    for (unsigned int j = t; j < len; j += 256) value = combine(op, value, x[(size_t)j * inner]);
    shared[t] = value;
    __syncthreads();
    for (unsigned int half = 128; half > 0; half /= 2) {
        if (t < half) shared[t] = combine(op, shared[t], shared[t + half]);
        __syncthreads();
    }
    if (t == 0) out[i] = shared[0];
}

#ifndef __HIP_PLATFORM_AMD__
// The reduced axis has its own stride. locate() indexes only surviving axes.
extern "C" __global__ void strided_view_reduce(
    const float *x, float *out, Strided s, unsigned len, unsigned stride, unsigned parallel)
{
    const unsigned i = parallel == 2 ? blockIdx.x * 8 + threadIdx.x / 32 :
                       parallel ? blockIdx.x : blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.count) return;
    size_t base, unused_b, unused_out;
    locate(s, i, base, unused_b, unused_out);
    x += base;
    if (s.op == 0) {
        double sum = 0;
        if (parallel == 2) {
            sum = sum_line_warp(x, len, stride);
            if (threadIdx.x % 32 != 0) return;
        } else if (parallel) {
            sum = block_sum<double>(len, 1, 0, [=](unsigned j) { return x[(size_t)j * stride]; });
            if (threadIdx.x != 0) return;
        } else {
            for (unsigned j = 0; j < len; ++j) sum += x[(size_t)j * stride];
        }
        out[i] = sum;
    } else if (parallel) {
        reduce_in_blocks_impl(x, out, len, stride, s.op - 1, true);
    } else {
        float value = neutral(s.op - 1);
        for (unsigned j = 0; j < len; ++j)
            value = combine(s.op - 1, value, x[(size_t)j * stride]);
        out[i] = value;
    }
}
#endif

extern "C" __global__ void reduce_in_blocks(const float *x, float *out, unsigned int len, unsigned int inner, unsigned int op)
{
    reduce_in_blocks_impl(x, out, len, inner, op);
}

extern "C" __global__ void reduce_in_blocks_f64(const double *x, double *out, unsigned int len, unsigned int inner, unsigned int op)
{
    reduce_in_blocks_impl(x, out, len, inner, op);
}

/// With a block of 256 threads for each line, each of which has a part of it.
template<class T>
__device__ __forceinline__ void cumulative_impl(const T *x, T *out, unsigned int len, unsigned int op)
{
    __shared__ T shared[2][256];
    const unsigned int t = threadIdx.x;
    x += (size_t)blockIdx.x * len;
    out += (size_t)blockIdx.x * len;
    const unsigned int from = (unsigned long long)len * t / 256, to = (unsigned long long)len * (t + 1) / 256;
    T value = neutral(op);
    for (unsigned int i = from; i < to; i++) value = combine(op, value, x[i]);
    shared[0][t] = value;
    __syncthreads();
    // Each step doubles the parts that a value covers.
    unsigned int now = 0;
    for (unsigned int step = 1; step < 256; step *= 2) {
        shared[1 - now][t] = t < step ? shared[now][t] : combine(op, shared[now][t - step], shared[now][t]);
        now = 1 - now;
        __syncthreads();
    }
    value = t == 0 ? neutral(op) : shared[now][t - 1];
    for (unsigned int i = from; i < to; i++) {
        value = combine(op, value, x[i]);
        out[i] = value;
    }
}

extern "C" __global__ void cumulative(const float *x, float *out, unsigned int len, unsigned int op)
{
    cumulative_impl(x, out, len, op);
}

extern "C" __global__ void cumulative_f64(const double *x, double *out, unsigned int len, unsigned int op)
{
    cumulative_impl(x, out, len, op);
}

/// One block for each line of `len` elements.
template<class T>
__device__ __forceinline__ void softmax_impl(const T *x, T *out, unsigned int len)
{
    __shared__ T shared[256];
    const unsigned int t = threadIdx.x;
    x += (size_t)blockIdx.x * len;
    out += (size_t)blockIdx.x * len;
    T value = -INFINITY;
    for (unsigned int i = t; i < len; i += 256) value = fmax(value, x[i]);
    shared[t] = value;
    __syncthreads();
    for (unsigned int half = 128; half > 0; half /= 2) {
        if (t < half) shared[t] = fmax(shared[t], shared[t + half]);
        __syncthreads();
    }
    const T largest = shared[0];
    __syncthreads();
    value = 0.0f;
    for (unsigned int i = t; i < len; i += 256) value += exp(x[i] - largest);
    shared[t] = value;
    __syncthreads();
    for (unsigned int half = 128; half > 0; half /= 2) {
        if (t < half) shared[t] += shared[t + half];
        __syncthreads();
    }
    for (unsigned int i = t; i < len; i += 256) out[i] = exp(x[i] - largest) / shared[0];
}

extern "C" __global__ void softmax(const float *x, float *out, unsigned int len)
{
    softmax_impl(x, out, len);
}

extern "C" __global__ void softmax_f64(const double *x, double *out, unsigned int len)
{
    softmax_impl(x, out, len);
}

/// `softmax` with a warp for each line.
extern "C" __global__ void warp_softmax(const float *x, float *out, unsigned int lines, unsigned int len)
{
    const unsigned int line = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (line >= lines) return;
    x += (size_t)line * len;
    out += (size_t)line * len;
    // For short lines keep up to four values per lane through both reductions.
    if (len > 128) {
        float largest = -INFINITY, sum = 0.0f;
        for (unsigned int i = lane; i < len; i += 32) largest = fmaxf(largest, x[i]);
        for (int d = 16; d; d >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, d));
        for (unsigned int i = lane; i < len; i += 32) sum += expf(x[i] - largest);
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        for (unsigned int i = lane; i < len; i += 32) out[i] = expf(x[i] - largest) / sum;
        return;
    }
    float values[4];
    float largest = -INFINITY, sum = 0.0f;
    #pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int i = lane + j * 32;
        if (i < len) {
            values[j] = x[i];
            largest = fmaxf(largest, values[j]);
        }
    }
    for (int d = 16; d; d >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, d));
    #pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        if (lane + j * 32 < len) {
            values[j] = expf(values[j] - largest);
            sum += values[j];
        }
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    #pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
        const unsigned int i = lane + j * 32;
        if (i < len) out[i] = values[j] / sum;
    }
}

/// The largest of `value(j)` for the `j` in `from..to`, for every thread of a
/// block of 256.
template <typename Value>
__device__ __forceinline__ float block_max(unsigned int from, unsigned int to, Value value)
{
    __shared__ float shared[256];
    const unsigned int t = threadIdx.x;
    float largest = -INFINITY;
    for (unsigned int j = from + t; j < to; j += 256) largest = fmaxf(largest, value(j));
    shared[t] = largest;
    __syncthreads();
    for (unsigned int half = 128; half > 0; half /= 2) {
        if (t < half) shared[t] = fmaxf(shared[t], shared[t + half]);
        __syncthreads();
    }
    largest = shared[0];
    __syncthreads();
    return largest;
}

/// The first step of `softmax` with `parts` blocks for each line. Each writes
/// its largest element, and the sum of the exponentials relative to it.
extern "C" __global__ void softmax_parts(
    const float *x, float *partial, unsigned int len, unsigned int parts)
{
    const unsigned int part = blockIdx.x % parts;
    x += (size_t)(blockIdx.x / parts) * len;
    const unsigned int from = (unsigned long long)len * part / parts;
    const unsigned int to = (unsigned long long)len * (part + 1) / parts;
    const float largest = block_max(from, to, [=](unsigned int j) { return x[j]; });
    // Another part may have a finite element.
    const float base = largest == -INFINITY ? 0.0f : largest;
    const float sum = block_sum(len, parts, part, [=](unsigned int j) { return expf(x[j] - base); });
    if (threadIdx.x == 0) {
        partial[2 * blockIdx.x] = largest;
        partial[2 * blockIdx.x + 1] = sum;
    }
}

/// The second step, with the same blocks.
extern "C" __global__ void softmax_join(
    const float *x, float *out, const float *partial, unsigned int len, unsigned int parts)
{
    const unsigned int line = blockIdx.x / parts, part = blockIdx.x % parts;
    x += (size_t)line * len;
    out += (size_t)line * len;
    partial += (size_t)line * parts * 2;
    const unsigned int from = (unsigned long long)len * part / parts;
    const unsigned int to = (unsigned long long)len * (part + 1) / parts;
    const float largest = block_max(0, parts, [=](unsigned int j) { return partial[2 * j]; });
    const float sum = block_sum(parts, 1, 0,
        [=](unsigned int j) { return expf(partial[2 * j] - largest) * partial[2 * j + 1]; });
    for (unsigned int i = from + threadIdx.x; i < to; i += 256) out[i] = expf(x[i] - largest) / sum;
}

/// Element `i` as a number that is larger for the elements that `top_k` puts
/// first: the larger ones, then those at a lower position. NaN comes last.
/// Never 0.
__device__ __forceinline__ unsigned long long top_key(float x, unsigned int i)
{
    const unsigned bits = __float_as_uint(x), size = bits & 0x7fffffffu;
    const unsigned order = size > 0x7f800000u ? 0
        : size == 0 ? 0x80000000u // -0 equals 0
        : bits >> 31 ? ~bits : bits | 0x80000000u;
    return (unsigned long long)order << 32 | ~i;
}

__device__ __forceinline__ float top_result(const float *x, unsigned long long key, unsigned int want_indices)
{
    const unsigned int i = ~(unsigned int)key;
    return want_indices ? __uint_as_float(i) : x[i];
}

/// For short lines. A thread for each element counts those that come before it.
extern "C" __global__ void top_k_ranks(
    const float *x, float *out, unsigned int lines, unsigned int len, unsigned int k, unsigned int want_indices)
{
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x, line = t / len, i = t % len;
    if (line >= lines) return;
    x += (size_t)line * len;
    const unsigned long long key = top_key(x[i], i);
    unsigned int rank = 0;
    for (unsigned int j = 0; j < len && rank < k; j++) rank += top_key(x[j], j) > key;
    if (rank < k) out[(size_t)line * k + rank] = top_result(x, key, want_indices);
}

/// For k = 1, with a warp for each line.
extern "C" __global__ void top_1(
    const float *x, float *out, unsigned int lines, unsigned int len, unsigned int want_indices)
{
    const unsigned int line = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (line >= lines) return;
    x += (size_t)line * len;
    unsigned long long best = 0;
    for (unsigned int i = lane; i < len; i += 32) best = max(best, top_key(x[i], i));
    for (int d = 16; d; d >>= 1) best = max(best, __shfl_down_sync(0xffffffff, best, d));
    if (lane == 0) out[line] = top_result(x, best, want_indices);
}

#define CANDIDATES 512

/// Sorts `count` keys, a power of two up to twice the threads, largest first.
__device__ __forceinline__ void sort_keys(unsigned long long *keys, unsigned int count)
{
    for (unsigned int size = 2; size <= count; size *= 2) {
        for (unsigned int step = size / 2; step > 0; step /= 2) {
            if (threadIdx.x < count / 2) {
                const unsigned int i = threadIdx.x / step * 2 * step + threadIdx.x % step;
                const unsigned long long a = keys[i], b = keys[i + step];
                if ((a < b) == ((i / size) % 2 == 0)) {
                    keys[i] = b;
                    keys[i + step] = a;
                }
            }
            __syncthreads();
        }
    }
}

/// Leaves the first `k` of the keys `from..to`, in order, in `keys`.
template <typename Key>
__device__ __forceinline__ void select_top(
    unsigned long long *keys, unsigned int from, unsigned int to, unsigned int k, Key key)
{
    __shared__ unsigned int found;
    const unsigned int t = threadIdx.x;
    // At least k keys are not below the k-th of the largest keys of each
    // thread, and usually few more.
    unsigned long long best = 0;
    for (unsigned int i = from + t; i < to; i += 256) best = max(best, key(i));
    // An argmax only needs the largest packed key. Preserve the same
    // tie and NaN ordering across partitions and their final merge.
    if (k == 1) {
        for (int d = 16; d; d >>= 1) best = max(best, __shfl_down_sync(0xffffffff, best, d));
        if (t % 32 == 0) keys[t / 32] = best;
        __syncthreads();
        if (t < 32) {
            best = t < 8 ? keys[t] : 0;
            for (int d = 4; d; d >>= 1) best = max(best, __shfl_down_sync(0xffffffff, best, d));
            if (t == 0) keys[0] = best;
        }
        __syncthreads();
        return;
    }
    keys[t] = best;
    __syncthreads();
    sort_keys(keys, 256);
    for (;;) {
        const unsigned long long least = keys[k - 1];
        __syncthreads();
        keys[t] = keys[t + 256] = 0;
        if (t == 0) found = 0;
        __syncthreads();
        for (unsigned int i = from + t; i < to; i += 256) {
            const unsigned long long candidate = key(i);
            if (candidate < least) continue;
            const unsigned int slot = atomicAdd(&found, 1);
            if (slot < CANDIDATES) keys[slot] = candidate;
        }
        __syncthreads();
        const unsigned int count = found;
        __syncthreads();
        sort_keys(keys, count <= 256 ? 256 : CANDIDATES);
        // If some did not fit, the k-th of those that did is a higher limit.
        if (count <= CANDIDATES) return;
    }
}

/// With `parts` blocks for each line. Each writes the first `k` keys of its
/// part to `partial`, or the results if it is the only one.
extern "C" __global__ void top_k(
    const float *x, float *out, unsigned long long *partial,
    unsigned int len, unsigned int k, unsigned int parts, unsigned int want_indices)
{
    __shared__ unsigned long long keys[CANDIDATES];
    const unsigned int part = blockIdx.x % parts, t = threadIdx.x;
    x += (size_t)(blockIdx.x / parts) * len;
    select_top(keys, (unsigned long long)len * part / parts, (unsigned long long)len * (part + 1) / parts, k,
        [=](unsigned int i) { return top_key(x[i], i); });
    if (t >= k) return;
    if (parts > 1) partial[(size_t)blockIdx.x * k + t] = keys[t];
    else out[(size_t)blockIdx.x * k + t] = top_result(x, keys[t], want_indices);
}

/// `MAX_SORTED` of tensor_engine_runtime::strided.
#define MAX_SORTED 2048

/// Sorts each line in a block of 256 threads, and writes the first `k` results.
extern "C" __global__ void sort_lines(
    const float *x, float *out, unsigned int len, unsigned int k, unsigned int want_indices)
{
    __shared__ unsigned long long keys[MAX_SORTED];
    const unsigned int t = threadIdx.x;
    x += (size_t)blockIdx.x * len;
    out += (size_t)blockIdx.x * k;
    unsigned int count = 512;
    while (count < len) count *= 2;
    for (unsigned int i = t; i < count; i += 256) keys[i] = i < len ? top_key(x[i], i) : 0;
    __syncthreads();
    for (unsigned int size = 2; size <= count; size *= 2) {
        for (unsigned int step = size / 2; step > 0; step /= 2) {
            for (unsigned int pair = t; pair < count / 2; pair += 256) {
                const unsigned int i = pair / step * 2 * step + pair % step;
                const unsigned long long a = keys[i], b = keys[i + step];
                if ((a < b) == ((i / size) % 2 == 0)) {
                    keys[i] = b;
                    keys[i + step] = a;
                }
            }
            __syncthreads();
        }
    }
    for (unsigned int i = t; i < k; i += 256) out[i] = top_result(x, keys[i], want_indices);
}

/// Merges the parts of each line of `top_k`.
extern "C" __global__ void top_k_join(
    const float *x, float *out, const unsigned long long *partial,
    unsigned int len, unsigned int k, unsigned int parts, unsigned int want_indices)
{
    __shared__ unsigned long long keys[CANDIDATES];
    const unsigned int t = threadIdx.x;
    x += (size_t)blockIdx.x * len;
    partial += (size_t)blockIdx.x * parts * k;
    select_top(keys, 0, parts * k, k, [=](unsigned int i) { return partial[i]; });
    if (t < k) out[(size_t)blockIdx.x * k + t] = top_result(x, keys[t], want_indices);
}

__device__ __forceinline__ int group_product(const signed char *q, const signed char *w, size_t step)
{
    // Issue all loads before the first use.
    int weights[GROUP], sum = 0;
    #pragma unroll
    for (unsigned int i = 0; i < GROUP; i++) weights[i] = w[i * step];
    #pragma unroll
    for (unsigned int i = 0; i < GROUP; i++) sum += (int)q[i] * weights[i];
    return sum;
}

// A warp reads four contiguous Q8 blocks of one column. Eight lanes
// reduce each exact integer dot product. Apply scales in K order,
// continuing from the previous panel without rounding a partial sum.
__device__ __forceinline__ void column_q8(
    const signed char *q, const float *scales, const signed char *blocks,
    unsigned groups, float *output, unsigned accumulate)
{
    const unsigned lane = threadIdx.x, part = lane % 8;
    float acc = accumulate && lane == 0 ? *output : 0.0f;
    for (unsigned first = 0; first < groups; first += 4) {
        const unsigned group = first + lane / 8;
        int dot = 0;
        float scale = 0;
        if (group < groups) {
            // A 34-byte block guarantees only two-byte alignment.
            const unsigned short *w = (const unsigned short *)(blocks + (size_t)group * 34);
            const unsigned packed = w[1 + part * 2] | ((unsigned)w[2 + part * 2] << 16);
            const int a = ((const int *)q)[group * 8 + part];
            dot = __dp4a(a, (int)packed, 0);
            scale = half_to_float(w[0]);
        }
        #pragma unroll
        for (int step = 4; step > 0; step /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, step, 8);
        const float product = (float)dot * scale;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float v = __shfl_sync(0xffffffff, product, i * 8);
            if (first + i < groups) acc = fmaf(v, scales[first + i], acc);
        }
    }
    if (lane == 0) *output = acc;
}

// Each block covers 8 column-major Q8 columns or 32 row-major Int8
// columns, optionally selected from a bank.
template <bool is_q8>
__device__ __forceinline__ void rows_8bit(
    const signed char *q, const float *scales, const signed char *bank,
    const unsigned int *indices, float *out, unsigned int *invalid,
    unsigned int k, unsigned int m, unsigned int groups, unsigned int matrices,
    unsigned int repeat, unsigned int period, unsigned int first_row, unsigned int accumulate)
{
    __shared__ float sums[8][32];
    const unsigned int row = first_row + blockIdx.y, lane = threadIdx.x, warp = threadIdx.y;
    const unsigned int col = blockIdx.x * 32 + lane;
    if (matrices != 0) {
        const unsigned int matrix = indices[row];
        if (matrix >= matrices) {
            if (lane == 0 && warp == 0) atomicExch(invalid, 1u);
            return;
        }
        bank += (size_t)matrix * m * (is_q8 ? groups * 34 : k);
    }
    const unsigned int stored = period == 0 ? row / repeat : row % period;
    q += (size_t)stored * k;
    scales += (size_t)stored * groups;
    if (is_q8) {
        const unsigned column = blockIdx.x * 8 + warp;
        if (column < m)
            column_q8(q, scales, bank + (size_t)column * groups * 34, groups,
                      out + (size_t)row * m + column, accumulate);
        return;
    }
    // Only the reducing warp reads the preceding panel's accumulator.
    float acc = accumulate && warp == 0 && col < m ? out[(size_t)row * m + col] : 0.0f;
    for (unsigned int first = 0; first < groups; first += 8) {
        const unsigned int group = first + warp;
        float product = 0.0f;
        if (group < groups && col < m) {
            const unsigned int start = group * GROUP;
            if (start + GROUP <= k) {
                product = (float)group_product(q + start, bank + (size_t)start * m + col, m);
            } else {
                int sum = 0;
                for (unsigned int i = start; i < k; i++)
                    sum += (int)q[i] * (int)bank[(size_t)i * m + col];
                product = (float)sum;
            }
        }
        sums[warp][lane] = product;
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (unsigned int i = 0; i < 8; i++)
                if (first + i < groups) acc = fmaf(sums[i][lane], scales[first + i], acc);
        }
        __syncthreads();
    }
    if (warp == 0 && col < m) out[(size_t)row * m + col] = acc;
}

extern "C" __global__ void rows_i8(
    const signed char *q, const float *scales, const signed char *bank,
    const unsigned int *indices, float *out, unsigned int *invalid,
    unsigned int k, unsigned int m, unsigned int groups, unsigned int matrices,
    unsigned int repeat, unsigned int period, unsigned int first_row, unsigned int accumulate)
{
    rows_8bit<false>(q, scales, bank, indices, out, invalid, k, m, groups, matrices, repeat, period, first_row, accumulate);
}

extern "C" __global__ void rows_q8(
    const signed char *q, const float *scales, const signed char *bank,
    const unsigned int *indices, float *out, unsigned int *invalid,
    unsigned int k, unsigned int m, unsigned int groups, unsigned int matrices,
    unsigned int repeat, unsigned int period, unsigned int first_row, unsigned int accumulate)
{
    rows_8bit<true>(q, scales, bank, indices, out, invalid, k, m, groups, matrices, repeat, period, first_row, accumulate);
}

// Expressions: chains of elementwise operations, evaluated in one launch.
// The Rust side is in src/expression.rs.

#define LEAVES 8
#define STEPS 32

struct Leaf {
    unsigned long long data;
    long long start;
    unsigned int steps[AXES];
    /// Along the axis that is added up.
    unsigned int reduce_step;
    /// 0 for elements of 32 bits, 1 for `Int8`, and 2 for `UInt8`.
    unsigned int kind, row_step;
};

/// Every step writes the register with its own number. Codes 0 to 4 match
/// elementwise_f32. 5 loads leaf `a`, 6 is the constant, and 14 converts the bits
/// of a `UInt32`.
struct Step {
    unsigned char op, a, b, unused;
    float constant;
};

struct Expression {
    unsigned long long out;
    long long out_start;
    unsigned int count, axes, leaves, steps, reduce_len, row_step;
    unsigned int dims[AXES], out_steps[AXES];
    Leaf leaf[LEAVES];
    Step step[STEPS];
};

__device__ __forceinline__ size_t locate_leaves(
    const Expression &e, unsigned int i, long long *at)
{
    long long out = e.out_start;
    for (unsigned int l = 0; l < e.leaves; l++) at[l] = e.leaf[l].start;
    for (int axis = (int)e.axes - 1; axis >= 0; axis--) {
        const unsigned int position = i % e.dims[axis];
        i /= e.dims[axis];
        out += (long long)position * e.out_steps[axis];
        for (unsigned int l = 0; l < e.leaves; l++)
            at[l] += (long long)position * e.leaf[l].steps[axis];
    }
    // After the within-part coordinates, i is the logical row. Shared
    // leaves have zero stride. This also works at the maximum tensor rank.
    if (e.row_step) {
        out += (long long)i * e.row_step;
        for (unsigned int l = 0; l < e.leaves; l++)
            at[l] += (long long)i * e.leaf[l].row_step;
    }
    return out;
}

__device__ __forceinline__ float load(const Leaf &leaf, long long at)
{
    switch (leaf.kind) {
        case 1: return (float)((const signed char *)leaf.data)[at];
        case 2: return (float)((const unsigned char *)leaf.data)[at];
        default: return ((const float *)leaf.data)[at];
    }
}

/// `j` is the position along the axis that is added up.
__device__ __forceinline__ float evaluate_range(
    const Expression &e, const long long *at, unsigned j,
    unsigned first, unsigned end, float reduced = 0.f)
{
    float r[STEPS];
    // Only the rounded reduction result crosses the register boundary.
    // Post-sum loads use the output coordinates (j = 0).
    if (first) r[first - 1] = reduced;
    for (unsigned int s = first; s < end; s++) {
        const Step step = e.step[s];
        float value = 0.0f;
        switch (step.op) {
            case 0: value = r[step.a] + r[step.b]; break;
            case 1: value = r[step.a] * r[step.b]; break;
            case 2: value = expf(r[step.a]); break;
            case 3: value = sqrtf(r[step.a]); break;
            case 4: value = 1.0f / r[step.a]; break;
            case 5: value = load(e.leaf[step.a], at[step.a] + (long long)j * e.leaf[step.a].reduce_step); break;
            case 6: value = step.constant; break;
            case 12: value = fabsf(r[step.a]); break;
            case 14: value = (float)__float_as_uint(r[step.a]); break;
            default: value = more_elementwise(step.op, r[step.a], r[step.b]); break;
        }
        r[s] = value;
    }
    return r[end - 1];
}

__device__ __forceinline__ float evaluate(const Expression &e, const long long *at, unsigned j)
{
    return evaluate_range(e, at, j, 0, e.steps);
}

// Two distinct loads and a running result. The host checks the register
// dependencies before dispatch. Keep the two offsets in registers as well.
extern "C" __global__ void expression_chain(Expression e)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    long long x = e.leaf[0].start, y = e.leaf[1].start, out = e.out_start;
    for (int axis = (int)e.axes - 1; axis >= 0; axis--) {
        const unsigned pos = i % e.dims[axis];
        i /= e.dims[axis];
        x += (long long)pos * e.leaf[0].steps[axis];
        y += (long long)pos * e.leaf[1].steps[axis];
        out += (long long)pos * e.out_steps[axis];
    }
    const float a = load(e.leaf[0], x + (long long)i * e.leaf[0].row_step);
    const float b = load(e.leaf[1], y + (long long)i * e.leaf[1].row_step);
    float v = 0;
    for (unsigned s = 2; s < e.steps; s++) {
        const Step op = e.step[s];
        const float lhs = op.a == 0 ? a : op.a == 1 ? b : v;
        const float rhs = op.b == 0 ? a : op.b == 1 ? b : v;
        switch (op.op) {
            case 0: v = lhs + rhs; break;
            case 1: v = lhs * rhs; break;
            case 2: v = expf(lhs); break;
            case 3: v = sqrtf(lhs); break;
            case 4: v = 1.0f / lhs; break;
            default: v = more_elementwise(op.op, lhs, rhs); break;
        }
    }
    ((float *)e.out)[out + (long long)i * e.row_step] = v;
}

// Separate multiply and add rounding matches the interpreted steps.
__device__ __forceinline__ float expr_mul(float x, float y) {
#ifdef __HIP_PLATFORM_AMD__
    #pragma clang fp contract(off)
    return x * y;
#else
    return __fmul_rn(x, y);
#endif
}

__device__ __forceinline__ float expr_normalize(float x, float sum, float scale, const Expression &e) {
    const float inv = 1.f / sqrtf(expr_mul(sum, e.step[2].constant)+e.step[4].constant);
    return (x * inv) * (scale + e.step[10].constant);
}

// Small expression programs use a fixed register per input. All strides,
// offsets and constants remain kernel parameters, independent of shape.
// A single logical row lets the outermost dimension skip division.
template<int N> struct ExprPosition {
    long long base[N];
    long long out;

    __device__ __forceinline__ ExprPosition(const Expression &e, unsigned i) {
        out = e.out_start;
        #pragma unroll
        for (int l = 0; l < N; ++l) base[l] = e.leaf[l].start;
        for (int a = (int)e.axes - 1; a >= 0; --a) {
            const unsigned p = a ? i % e.dims[a] : i;
            if (a) i /= e.dims[a];
            out += (long long)p * e.out_steps[a];
            #pragma unroll
            for (int l = 0; l < N; ++l)
                base[l] += (long long)p * e.leaf[l].steps[a];
        }
    }

    __device__ __forceinline__ float read(const Expression &e, int l, unsigned j = 0) const {
        const Leaf &x = e.leaf[l];
        return ((const float *)x.data)[base[l] + (long long)j * x.reduce_step];
    }
};

extern "C" __global__ void expression_register_map(Expression e, unsigned op)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    float *out = (float *)e.out;
    switch (op) {
    case 0: {
        ExprPosition<1> p(e, i);
        out[p.out] = p.read(e, 0);
        break;
    }
    case 1: {
        ExprPosition<2> p(e, i);
        out[p.out] = p.read(e, 0) * p.read(e, 1);
        break;
    }
    case 2: {
        ExprPosition<2> p(e, i);
        out[p.out] = p.read(e, 0) + p.read(e, 1);
        break;
    }
    case 3: {
        ExprPosition<3> p(e, i);
        const float product = expr_mul(p.read(e, 1), p.read(e, 2));
        out[p.out] = p.read(e, 0) + product;
        break;
    }
    case 4: {
        ExprPosition<3> p(e, i);
        out[p.out] = expr_normalize(p.read(e, 0), p.read(e, 1), p.read(e, 2), e);
        break;
    }
    case 5: {
        ExprPosition<2> p(e, i);
        const float x = p.read(e, 1) * e.step[3].constant;
        const float y = sqrtf(fmaxf(fabsf(x), e.step[6].constant));
        const float z = e.step[9].constant, a = e.step[12].constant;
        const float sign = (float)(z < x) + expr_mul((float)(x < z), a);
        out[p.out] = p.read(e, 0) * (1.f / (e.step[1].constant + expf(y*sign*a)));
        break;
    }
    case 6: {
        ExprPosition<3> p(e, i);
        const float z = p.read(e, 2);
        const float gate = 1.f / (e.step[4].constant + expf(z*e.step[5].constant));
        out[p.out] = (p.read(e, 0)+p.read(e, 1)) + expr_mul(z, gate);
        break;
    }
    case 7: {
        ExprPosition<1> p(e, i);
        out[p.out] = p.read(e, 0)*e.step[1].constant;
        break;
    }
    case 8: {
        ExprPosition<1> p(e, i);
        out[p.out] = p.read(e, 0)+e.step[1].constant;
        break;
    }
    case 9: {
        ExprPosition<1> p(e, i);
        const float x = p.read(e, 0);
        out[p.out] = x * (1.f/(e.step[1].constant+expf(x*e.step[2].constant)));
        break;
    }
    case 10: {
        ExprPosition<2> p(e, i);
        out[p.out] = p.read(e, 0) * (1.f/(e.step[1].constant+expf(p.read(e, 1)*e.step[3].constant)));
        break;
    }
    case 11: {
        ExprPosition<5> p(e, i);
        const float gate = 1.f / (e.step[3].constant + expf(p.read(e, 3) * e.step[5].constant));
        const float value = p.read(e, 1) + expr_mul(p.read(e, 2), gate);
        out[p.out] = p.read(e, 0) + expr_mul(value, p.read(e, 4));
        break;
    }
    }
}

// Reduction selector 1 squares one leaf, 2 takes a product, 3 gates
// a product with a sigmoid, and 6 multiplies normalized inputs. Selector
// 3 has only two inputs. The classifier rejects all other reductions.
template<int N>
__device__ __forceinline__ float expr_item(const Expression &e, const ExprPosition<N == 3 ? 2 : N> &p, unsigned j) {
    const float x = p.read(e, 0, j);
    if (N == 1) return x * x;
    if (N == 2) return x * p.read(e, 1, j);
    if (N == 6) return expr_normalize(x, p.read(e, 1, j), p.read(e, 2, j), e)
        * expr_normalize(p.read(e, 3, j), p.read(e, 4, j), p.read(e, 5, j), e);
    return x*(1.f/(e.step[1].constant+expf(p.read(e, 1, j)*e.step[3].constant)));
}

template<int N>
__device__ __forceinline__ void expr_short(const Expression &e, unsigned i) {
    ExprPosition<N == 3 ? 2 : N> p(e, i);
    double sum = 0;
    for (unsigned j = 0; j < e.reduce_len; ++j) sum += expr_item<N>(e, p, j);
    ((float *)e.out)[p.out] = sum;
}

// Short sums followed by a gate, an optional residual pair, or scaling.
// Preserve the interpreter's rounding boundaries and sequential FP64 sum.
template<int Op>
__device__ __forceinline__ void expr_short_post(const Expression &e, unsigned i) {
    constexpr int first = Op == 5 ? 2 : 0;
    ExprPosition<first + 2> p(e, i);
    double sum = 0;
    for (unsigned j = 0; j < e.reduce_len; ++j) {
        if constexpr (Op == 7) sum += expr_item<3>(e, p, j);
        else sum += expr_mul(p.read(e, first, j), p.read(e, first + 1, j));
    }
    const float x = (float)sum;
    float result;
    if constexpr (Op == 7) {
        result = expr_mul(x, e.step[9].constant);
    } else {
        constexpr int c = Op == 5 ? 6 : 3;
        const float gate = 1.f / (e.step[c].constant + expf(expr_mul(x, e.step[c+1].constant)));
        result = expr_mul(x, gate);
        if constexpr (Op == 5) result = (p.read(e, 0) + p.read(e, 1)) + result;
    }
    ((float *)e.out)[p.out] = result;
}

extern "C" __global__ void expression_register_sum(Expression e, unsigned op) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    if (op == 2) expr_short<2>(e, i);
    else if (op == 3) expr_short<3>(e, i);
    else if (op == 4) expr_short_post<4>(e, i);
    else if (op == 5) expr_short_post<5>(e, i);
    else expr_short_post<7>(e, i);
}

template<int N>
__device__ __forceinline__ void expr_long(const Expression &e, double *partial, unsigned parts) {
    ExprPosition<N> p(e, blockIdx.x / parts);
    const double sum = block_sum<double>(e.reduce_len, parts, blockIdx.x % parts,
        [&](unsigned j) { return expr_item<N>(e, p, j); });
    if (!threadIdx.x) {
        if (parts > 1) partial[blockIdx.x] = sum;
        else ((float *)e.out)[p.out] = sum;
    }
}

extern "C" __global__ void expression_register_long_sum(Expression e, unsigned op, double *partial, unsigned parts) {
    if (op == 1) expr_long<1>(e, partial, parts);
    else if (op == 2) expr_long<2>(e, partial, parts);
    else expr_long<6>(e, partial, parts);
}

extern "C" __global__ void expression_map(Expression e)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    long long at[LEAVES];
    const size_t out = locate_leaves(e, i, at);
    // A copy keeps the bits of any type.
    ((float *)e.out)[out] = e.steps == 1 && e.leaves == 1 && e.leaf[0].kind == 0
        ? ((const float *)e.leaf[0].data)[at[0]] : evaluate(e, at, 0);
}

struct StencilIndices {
    const unsigned int *map[LEAVES];
};

// A single flat part. All indirect leaves cover the full output in order.
// Issue the independent index reads before evaluating the pointwise program.
extern "C" __global__ void expression_stencil(Expression e, StencilIndices indices, unsigned int *invalid)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    // Neighbor IDs are relative to one field, even for per-row maps.
    // Compute the row once, including for partial final thread blocks.
    const unsigned int cells = e.dims[0];
    const unsigned int row = e.row_step ? i / cells : 0;
    const unsigned int cell = i - row * cells;
    long long at[LEAVES];
    bool bad = false;
    #pragma unroll
    for (unsigned int l = 0; l < LEAVES; ++l) {
        if (l < e.leaves) {
            const unsigned int *map = indices.map[l];
            const Leaf &leaf = e.leaf[l];
            const long long base = (long long)row * leaf.row_step;
            if (map) {
                const unsigned int j = map[(size_t)row * leaf.reduce_step + cell];
                bad |= j >= cells;
                at[l] = base + j;
            } else {
                at[l] = base + leaf.start + (long long)cell * leaf.steps[0];
            }
        }
    }
    const size_t out = e.out_start + (long long)row * e.row_step + (long long)cell * e.out_steps[0];
    if (bad) {
        ((float *)e.out)[out] = 0.0f;
        atomicExch(invalid, 1u);
        return;
    }
    ((float *)e.out)[out] = evaluate(e, at, 0);
}

// A fused consumer runs once, after combining all partial sums. Round at
// the original Float32 storage boundary, even when the accumulator is double.
template<bool Post>
__device__ __forceinline__ void store_sum(
    const Expression &e, const long long *at, size_t out, double sum)
{
    const float value = (float)sum;
    ((float *)e.out)[out] = Post
        ? evaluate_range(e, at, 0, e.step[0].unused, e.steps, value)
        : value;
}

/// Adds in order, in one thread for each result.
template<bool Post>
__device__ __forceinline__ void do_expression_sum(const Expression &e)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.count) return;
    long long at[LEAVES];
    const size_t out = locate_leaves(e, i, at);
    double sum = 0.0f;
    for (unsigned int j = 0; j < e.reduce_len; j++) sum += evaluate_range(e, at, j, 0, Post ? e.step[0].unused : e.steps);
    store_sum<Post>(e, at, out, sum);
}

// Eight independent reductions per block for batches of medium-sized sums.
template<bool Post>
__device__ __forceinline__ void do_expression_warp_sum(const Expression &e)
{
    const unsigned i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= e.count) return;
    const unsigned lane = threadIdx.x % 32;
    long long at[LEAVES];
    const size_t out = locate_leaves(e, i, at);
    double sum = 0;
    for (unsigned j = lane; j < e.reduce_len; j += 32) sum += evaluate_range(e, at, j, 0, Post ? e.step[0].unused : e.steps);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) store_sum<Post>(e, at, out, sum);
}

/// Adds in a tree, with `parts` blocks for each result. Faster for long sums.
/// Several parts go to `partial`, for `expression_join_sums`.
template<bool Post>
__device__ __forceinline__ void do_expression_long_sum(const Expression &e, double *partial, unsigned int parts)
{
    long long at[LEAVES];
    const size_t out = locate_leaves(e, blockIdx.x / parts, at);
    const double sum = block_sum<double>(e.reduce_len, parts, blockIdx.x % parts,
        [&](unsigned int j) { return evaluate_range(e, at, j, 0, Post ? e.step[0].unused : e.steps); });
    if (!threadIdx.x) {
        if (parts > 1) partial[blockIdx.x] = sum;
        else store_sum<Post>(e, at, out, sum);
    }
}

/// Adds the parts of each result of `expression_long_sum`.
template<bool Post>
__device__ __forceinline__ void do_expression_join_sums(const Expression &e, const double *partial, unsigned int parts)
{
    long long at[LEAVES];
    const size_t out = locate_leaves(e, blockIdx.x, at);
    partial += (size_t)blockIdx.x * parts;
    const double sum = block_sum<double>(parts, 1, 0, [=](unsigned int j) { return partial[j]; });
    if (threadIdx.x == 0) store_sum<Post>(e, at, out, sum);
}

extern "C" __global__ void expression_sum(Expression e)
{
    do_expression_sum<false>(e);
}

extern "C" __global__ void expression_post_sum(Expression e)
{
    do_expression_sum<true>(e);
}

extern "C" __global__ void expression_warp_sum(Expression e)
{
    do_expression_warp_sum<false>(e);
}

extern "C" __global__ void expression_post_warp_sum(Expression e)
{
    do_expression_warp_sum<true>(e);
}

extern "C" __global__ void expression_long_sum(Expression e, double *partial, unsigned int parts)
{
    do_expression_long_sum<false>(e, partial, parts);
}

extern "C" __global__ void expression_post_long_sum(Expression e, double *partial, unsigned int parts)
{
    do_expression_long_sum<true>(e, partial, parts);
}

extern "C" __global__ void expression_join_sums(Expression e, const double *partial, unsigned int parts)
{
    do_expression_join_sums<false>(e, partial, parts);
}

extern "C" __global__ void expression_post_join_sums(Expression e, const double *partial, unsigned int parts)
{
    do_expression_join_sums<true>(e, partial, parts);
}

#ifndef __HIP_PLATFORM_AMD__
#include <cuda_fp16.h>
#endif
#include "q81_pack.cuh"
#include "dense_mmq.cuh"
#include "grouped.cu"

// Pack four adjacent activations per lane for intermediate grouped rows.
// Each eight-lane subgroup produces exactly one 32-value Q8_1 block.
extern "C" __global__ void pack_grouped_rows(const float4 *input, signed char *out,
                                              unsigned count, unsigned k) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count/4) return;
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    const float4 v = input[i];
    float a = fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    #pragma unroll
    for (int d=4; d; d>>=1) a = fmaxf(a,__shfl_xor_sync(mask,a,d,8));
    const float scale = a / 127.f;
    const float values[] = {v.x,v.y,v.z,v.w};
    unsigned packed = 0;
    int sum = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        const int code = scale > 0.f ? (int)roundf(values[j]/scale) : 0;
        packed |= (unsigned(code)&255u) << (j*8);
        sum += code;
    }
    const unsigned col = (i*4)%k;
    signed char *row = out+(size_t)(i*4/k)*(k/32*36);
    *reinterpret_cast<unsigned *>(row+col) = packed;
    #pragma unroll
    for (int d=4; d; d>>=1) sum += __shfl_down_sync(mask,sum,d,8);
    if (!(col%32)) reinterpret_cast<unsigned *>(row+k)[col/32] = half_pair(scale,scale*sum);
}

// A double and an index do not fit the packed 64-bit Float32 sort key.
// Keep indices and compare original values, with NaNs last and stable ties.
__device__ __forceinline__ bool before_f64(const double *x, unsigned i, unsigned j)
{
    if (i == ~0u) return false;
    if (j == ~0u) return true;
    const double a = x[i], b = x[j];
    if (isnan(a) != isnan(b)) return isnan(b);
    return a > b || (!(a < b) && i < j);
}

extern "C" __global__ void top_k_f64(
    const double *x, void *out, unsigned len, unsigned k, unsigned indices)
{
    __shared__ unsigned best[256];
    const unsigned t = threadIdx.x;
    x += (size_t)blockIdx.x * len;
    unsigned previous = ~0u;
    for (unsigned rank = 0; rank < k; ++rank) {
        unsigned winner = ~0u;
        for (size_t j = t; j < len; j += 256) {
            if (rank && !before_f64(x, previous, j)) continue;
            if (before_f64(x, j, winner)) winner = j;
        }
        best[t] = winner;
        __syncthreads();
        for (unsigned step = 128; step; step >>= 1) {
            if (t < step && before_f64(x, best[t + step], best[t])) best[t] = best[t + step];
            __syncthreads();
        }
        previous = best[0];
        if (t == 0) {
            const size_t dst = (size_t)blockIdx.x * k + rank;
            if (indices) ((unsigned *)out)[dst] = previous;
            else ((double *)out)[dst] = x[previous];
        }
        __syncthreads();
    }
}

extern "C" __global__ void set_contains(
    const unsigned *set, const unsigned *input, unsigned *out,
    unsigned count, unsigned len, unsigned queries, unsigned set_step, unsigned query_step)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / queries;
    const unsigned value = input[row * query_step + i % queries];
    set += row * set_step;
    for (unsigned j = 0; j < len; ++j) {
        if (set[j] == value) { out[i] = 1; return; }
    }
    out[i] = 0;
}

extern "C" __global__ void dequantize_q8(
    const unsigned char *weights, float *out, unsigned count,
    unsigned n, unsigned m, unsigned stored)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned x = i % stored;
    const unsigned column = x / (n * m) * m + x % m;
    const unsigned index = column * n + x / m % n;
    const auto *block = weights + (size_t)(index / 32) * 34;
    const float scale = half_to_float(block[0] | (unsigned(block[1]) << 8));
    out[i] = scale * static_cast<signed char>(block[2 + index % 32]);
}

__device__ __forceinline__ bool earlier(const void *x, unsigned i, unsigned j, unsigned fp64)
{
    if (fp64) return before_f64((const double *)x, i, j);
    if (i == ~0u) return false;
    if (j == ~0u) return true;
    const float *v = (const float *)x;
    return top_key(v[i], i) > top_key(v[j], j);
}

extern "C" __global__ void large_top_k(
    const void *input, const unsigned *src, unsigned *dst,
    unsigned len, unsigned k, unsigned indices, unsigned stride,
    unsigned width, unsigned runs, unsigned groups, unsigned cap, unsigned fp64)
{
    __shared__ unsigned tile[256];
    const unsigned group = blockIdx.x, t = threadIdx.x;
    const void *x = (const unsigned *)input + (size_t)(group / groups / runs) * len * (1 + fp64);
    const unsigned run = group / groups, line = run / runs, pair = run % runs;
    const unsigned offset = pair * width * 2, remaining = len - offset;
    const unsigned rank = group % groups * 256 + t;
    const unsigned start = line * stride;
    unsigned winner;
    if (width == 128) {
        // Bitonic sort of one tile, padding the tail with invalid indices.
        tile[t] = t < remaining ? offset + t : ~0u;
        __syncthreads();
        for (unsigned size = 2; size <= 256; size *= 2) {
            for (unsigned step = size / 2; step; step /= 2) {
                if (t < 128) {
                    const unsigned i = 2 * t - t % step;
                    const unsigned a = tile[i], b = tile[i + step];
                    if (earlier(x, b, a, fp64) == ((i & size) == 0)) {
                        tile[i] = b;
                        tile[i + step] = a;
                    }
                }
                __syncthreads();
            }
        }
        winner = tile[t];
    } else {
        if (rank >= min(cap, remaining)) return;
        const unsigned pitch = min(width, k), base = start + pair * 2 * pitch;
        const unsigned na = min(pitch, remaining);
        const unsigned nb = remaining > width ? min(pitch, remaining - width) : 0;
        // Partition the first rank elements between the two sorted runs.
        // Every lane finds its own partition, including an unpaired tail.
        unsigned lo = rank > nb ? rank - nb : 0, hi = min(rank, na);
        while (lo < hi) {
            const unsigned i = lo + (hi - lo) / 2, j = rank - i;
            if (earlier(x, src[base + i], src[base + pitch + j - 1], fp64)) lo = i + 1;
            else hi = i;
        }
        const unsigned j = rank - lo;
        const unsigned a = lo < na ? src[base + lo] : ~0u;
        const unsigned b = j < nb ? src[base + pitch + j] : ~0u;
        winner = earlier(x, a, b, fp64) ? a : b;
    }
    if (rank >= min(cap, remaining)) return;
    if (runs > 1) dst[start + pair * cap + rank] = winner;
    else if (indices) dst[line * k + rank] = winner;
    else if (fp64) ((double *)dst)[line * k + rank] = ((const double *)x)[winner];
    else dst[line * k + rank] = ((const unsigned *)x)[winner];
}

// A private destination only needs patch lanes. For shared inputs,
// select the final value of each lane without an intermediate copy.
extern "C" __global__ void resident_update(const unsigned char *base,
    const unsigned char *patch, unsigned char *out, unsigned count,
    unsigned pitch, unsigned start, unsigned width, unsigned unit, unsigned inplace)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned dst = i, src = i;
    const unsigned char *input = patch;
    // A single contiguous span needs no per-lane division.
    if (inplace && count == width) {
        dst = start + i;
    } else if (!inplace && count == pitch) {
        if (i >= start && i - start < width)
            src = i - start;
        else
            input = base;
    } else if (inplace) {
        dst = (i / width) * pitch + start + i % width;
    } else {
        unsigned col = i % pitch;
        if (col >= start && col - start < width)
            src = (i / pitch) * width + col - start;
        else
            input = base;
    }
    if (unit == 4)
        ((unsigned *)out)[dst] = ((const unsigned *)input)[src];
    else
        out[dst] = input[src];
}

// Pass the row addresses in kernel parameter space, avoiding a separate
// device allocation and pointer-table upload.
struct RowPointers { const float *row[256]; };
extern "C" __global__ void pack_rows_f32(RowPointers inputs, float *out, unsigned width)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width)
        out[(unsigned long long)blockIdx.y * width + i] = inputs.row[blockIdx.y][i];
}

// Keep the recurrence and reduction order identical across state layouts.
template<bool Full>
__device__ __forceinline__ void scan_steps(
    float (&s)[4], unsigned lane, unsigned b, unsigned col,
    unsigned steps, unsigned batch, unsigned rows, unsigned cols,
    const float *key, const float *target, const float *query,
    const float *decay, const float *gain, float *__restrict__ output)
{
    // Expose independent loads for subsequent samples before the current
    // warp reduction finishes. Only the state depends on the prior step.
    #pragma unroll (Full ? 8 : 1)
    for (unsigned t = 0; t < steps; ++t) {
        const unsigned sample = t * batch + b;
        const unsigned j = sample * cols + col;
        float pred = 0, k[4] = {};
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = lane + 32*i;
            if (Full || r < rows) {
                s[i] *= decay[sample];
                k[i] = key[sample * (Full ? 128 : rows) + r];
                pred = fmaf(k[i], s[i], pred);
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            pred += __shfl_xor_sync(0xffffffff, pred, d);
        const float residual = gain[sample] * (target[j] - pred);
        float y = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = lane + 32*i;
            if (Full || r < rows) {
                s[i] = fmaf(k[i], residual, s[i]);
                y = fmaf(query[sample * (Full ? 128 : rows) + r], s[i], y);
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            y += __shfl_down_sync(0xffffffff, y, d);
        if (!lane) output[j] = y;
    }
}

// Each logical warp owns one state column throughout the sequence.
// wave.h keeps the two halves of a HIP wave64 independent.
extern "C" __global__ void rank_one_scan_f32(
    const float *__restrict__ initial, const float *__restrict__ key, const float *__restrict__ target,
    const float *__restrict__ query, const float *__restrict__ decay, const float *__restrict__ gain,
    float *__restrict__ state, float *__restrict__ output,
    unsigned steps, unsigned batch, unsigned rows, unsigned cols,
    unsigned long long oi, unsigned long long ok, unsigned long long ot,
    unsigned long long oq, unsigned long long od, unsigned long long og)
{
    const unsigned lane = threadIdx.x % 32;
    initial += oi; key += ok; target += ot;
    query += oq; decay += od; gain += og;
#ifndef __HIP_PLATFORM_AMD__
    if (blockDim.x == 256) {
        // Eight warps stage adjacent columns. Padding makes column reads
        // conflict-free. The host selects only complete 128 x 8 tiles.
        __shared__ float tile[128][9];
        const unsigned warp = threadIdx.x / 32;
        const unsigned x = threadIdx.x % 8, y = threadIdx.x / 8;
        for (size_t p = size_t(blockIdx.x)*8; p < batch*cols; p += gridDim.x*8) {
            const unsigned b = p / cols, col = p % cols;
            const size_t base = size_t(b)*128*cols + col;
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                tile[y + 32*i][x] = initial[base + (y + 32*i)*cols + x];
            __syncthreads();
            float s[4];
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) s[i] = tile[lane + 32*i][warp];
            scan_steps<true>(s, lane, b, col + warp, steps, batch, rows, cols,
                key, target, query, decay, gain, output);
            __syncthreads();
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) tile[lane + 32*i][warp] = s[i];
            __syncthreads();
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                state[base + (y + 32*i)*cols + x] = tile[y + 32*i][x];
            if (p + gridDim.x*8 < batch*cols) __syncthreads();
        }
        return;
    }
#endif
    for (size_t p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         p < batch * cols; p += gridDim.x * blockDim.x / 32) {
        const unsigned b = p / cols, col = p % cols;
        const unsigned first = b * rows * cols + col;
        float s[4] = {};
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = lane + 32*i;
            if (r < rows) s[i] = initial[first + r*cols];
        }
        scan_steps<false>(s, lane, b, col, steps, batch, rows, cols,
            key, target, query, decay, gain, output);
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = lane + 32*i;
            if (r < rows) state[first + r*cols] = s[i];
        }
    }
}

// Round to nearest even while preserving NaN payload classification.
extern "C" __global__ void pack_bf16(const float *src, unsigned short *dst,
                                    unsigned long long start, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned bits = __float_as_uint(src[start + i]);
    dst[i] = (bits & 0x7fffffff) > 0x7f800000 ? 0x7fc0 :
        (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Small output, long reduction. Eight warps cooperate on a single row.
extern "C" __global__ void narrow_f32_gemv(
    const float *w, const float *x, float *out, unsigned k,
    unsigned long long start, unsigned long long offset) {
    w += start + (size_t)blockIdx.x*k;
    x += offset;
    const unsigned tid = threadIdx.x;
    float sum = 0.f;
    #pragma unroll 4
    for (unsigned i=tid; i<k; i+=256) sum = fmaf(w[i], x[i], sum);
    for (int d=16; d; d>>=1) sum += __shfl_down_sync(0xffffffff, sum, d);
    __shared__ float partial[8];
    if (!(tid%32)) partial[tid/32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < 8 ? partial[tid] : 0.f;
        for (int d=4; d; d>>=1) sum += __shfl_down_sync(0xffffffff, sum, d);
        if (!tid) out[blockIdx.x] = sum;
    }
}

extern "C" __global__ void bf16_gemv(
    const unsigned short *w, const float *x, float *out, unsigned rows,
    unsigned k, unsigned long long start, unsigned long long offset) {
    const unsigned r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint2 *matrix = (const uint2 *)(w + start + (size_t)r * k);
    const float4 *v = (const float4 *)(x + offset);
    float accum = 0.f;
    #pragma unroll 4
    for (unsigned i = threadIdx.x; i < k/4; i += 32) {
        uint2 a = matrix[i];
        const float *p = x + offset + 4*i;
        float4 b = ((size_t)p & 15) ? make_float4(p[0], p[1], p[2], p[3]) : v[i];
        accum = fmaf(__uint_as_float(a.x << 16), b.x, accum);
        accum = fmaf(__uint_as_float(a.x & 0xffff0000), b.y, accum);
        accum = fmaf(__uint_as_float(a.y << 16), b.z, accum);
        accum = fmaf(__uint_as_float(a.y & 0xffff0000), b.w, accum);
    }
    for (int d=16; d; d>>=1) accum += __shfl_down_sync(0xffffffff, accum, d);
    if (threadIdx.x == 0) out[r] = accum;
}

extern "C" __global__ void selected_column_f32(
    const float *bank, const float *indices, const float *vectors, float *out,
    unsigned *invalid, unsigned matrices, unsigned rows, unsigned k, unsigned step) {
    const unsigned choice = blockIdx.y;
    const unsigned row = 4*blockIdx.x + threadIdx.y;
    if (row >= rows) return;
    const unsigned id = __float_as_uint(indices[choice]);
    const size_t dst = (size_t)choice * rows + row;
    if (id >= matrices) {
        if (!threadIdx.x) {
            if (row == 0) atomicExch(invalid, 1u);
            out[dst] = 0.f;
        }
        return;
    }
    const float *w = bank + ((size_t)id*rows + row)*k;
    const float *x = vectors + (size_t)choice*step;
    float sum=0.f;
    #pragma unroll 4
    for (size_t i=threadIdx.x; i<k; i+=32) sum=fmaf(w[i],x[i],sum);
    for (int d=16; d; d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if (!threadIdx.x) out[dst]=sum;
}
