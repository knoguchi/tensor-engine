/* Up to eight numbers, passed to a kernel by value. */
typedef struct { unsigned int v[8]; } U32x8;
typedef struct { unsigned long long v[8]; } U64x8;
#define GROUP 32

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
    float inv = 1.0f / s;
    for (unsigned int i = start; i < end; i++) {
        float v;
        if (isfinite(inv)) {
            v = rintf(xs[i] * inv);
        } else {
            // The scale is subnormal, so the reciprocal does not fit in a float.
            v = (float)rint((double)xs[i] / ((double)maxabs / 127.0));
        }
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        qs[i] = (signed char)v;
    }
    scales[idx] = s;
}

/* Same as `quantize` for rows whose length is a multiple of 32: one warp per
 * group, each lane rounds one value. Gives the same values and scales. */
extern "C" __global__ void quantize_group(
    const float *x, signed char *q, float *scales,
    unsigned int rows, unsigned int n, unsigned int blocks)
{
    unsigned int g = blockIdx.x;
    if (g >= rows * blocks) {
        return;
    }
    unsigned int lane = threadIdx.x;
    unsigned int r = g / blocks;
    unsigned int b = g % blocks;
    float v = x[(size_t)r * n + b * GROUP + lane];
    bool finite = __all_sync(0xffffffffu, isfinite(v));
    float maxabs = fabsf(v);
    for (int offset = 16; offset > 0; offset >>= 1) {
        maxabs = fmaxf(maxabs, __shfl_down_sync(0xffffffffu, maxabs, offset));
    }
    maxabs = __shfl_sync(0xffffffffu, maxabs, 0);
    signed char *qs = q + (size_t)r * n + b * GROUP;
    if (!finite) {
        scales[g] = __int_as_float(0x7fc00000);
        qs[lane] = 0;
        return;
    }
    if (maxabs == 0.0f) {
        scales[g] = 0.0f;
        qs[lane] = 0;
        return;
    }
    float s = maxabs / 127.0f;
    float inv = 1.0f / s;
    float w;
    if (isfinite(inv)) {
        w = rintf(v * inv);
    } else {
        w = (float)rint((double)v / ((double)maxabs / 127.0));
    }
    w = fminf(fmaxf(w, -127.0f), 127.0f);
    qs[lane] = (signed char)w;
    if (lane == 0) {
        scales[g] = s;
    }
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

/*
 * Elementwise binary operator on Float32, with broadcasting as the CPU does.
 * One thread per output element. `op` is 0 for addition and 1 for
 * multiplication. `dims` are the output dimensions, `*_strides` the element
 * steps of each operand along them (0 where the operand has size 1).
 * `per_row` is the number of output elements of one row, and `*_row` the
 * elements of one row of an operand, 0 when the operand is a constant.
 */
extern "C" __global__ void binary_f32(
    const float *a, const float *b, float *out,
    unsigned long long total, unsigned int op, unsigned int rank,
    U32x8 dims,
    U64x8 a_strides, U64x8 b_strides,
    unsigned long long per_row, unsigned long long a_row, unsigned long long b_row)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    unsigned long long a_off = 0;
    unsigned long long b_off = 0;
    /* Unrolled over the eight axes, so the parameters stay in registers. */
    #pragma unroll
    for (int k = 7; k >= 0; k--) {
        if (k < (int)rank) {
            unsigned long long coord = pos % dims.v[k];
            pos /= dims.v[k];
            a_off += coord * a_strides.v[k];
            b_off += coord * b_strides.v[k];
        }
    }
    float x = a[row * a_row + a_off];
    float y = b[row * b_row + b_off];
    out[i] = op == 0 ? x + y : x * y;
}

/*
 * Elementwise unary operator on Float32, one thread per element. `op` is 0
 * for exp, 1 for sqrt and 2 for reciprocal. `per_row` is the number of
 * elements of a row, and `in_row` the elements of one row of the input, 0
 * when the input is a constant.
 */
extern "C" __global__ void unary_f32(
    const float *in, float *out, unsigned long long total,
    unsigned int op, unsigned long long per_row, unsigned long long in_row)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    float x = in[row * in_row + pos];
    float y;
    if (op == 0) {
        y = expf(x);
    } else if (op == 1) {
        y = sqrtf(x);
    } else {
        y = 1.0f / x;
    }
    out[i] = y;
}

/* Sets every element of `out` to `value`. */
extern "C" __global__ void fill_f32(float *out, unsigned long long total, float value)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < total) {
        out[i] = value;
    }
}

/*
 * Sum along an axis of Float32, one thread per output element. The sum runs
 * in the order of the CPU. `len` is the size of the axis, and `inner` the
 * product of the sizes after it. `out_per_row` is the number of output
 * elements of a row, and `in_row` the elements of one row of the input, 0
 * when the input is a constant.
 */
extern "C" __global__ void reduce_sum_f32(
    const float *in, float *out, unsigned long long total,
    unsigned long long out_per_row, unsigned long long in_row,
    unsigned long long len, unsigned long long inner)
{
    /* One block of 256 threads per output: the threads sum parts of the axis,
     * then add the parts in shared memory. */
    __shared__ float red[256];
    unsigned long long i = blockIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / out_per_row;
    unsigned long long pos = i % out_per_row;
    unsigned long long outer = pos / inner;
    unsigned long long inside = pos % inner;
    const float *block = in + row * in_row + outer * len * inner + inside;
    unsigned int t = threadIdx.x;
    float sum = 0.0f;
    for (unsigned long long j = t; j < len; j += blockDim.x) {
        sum += block[j * inner];
    }
    red[t] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] += red[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        out[i] = red[0];
    }
}

/*
 * Softmax along the last axis of Float32, one thread per line of `len`
 * elements. Subtracts the largest element first, as the CPU does.
 * `lines_per_row` is the number of lines of a row, and `in_row` the elements
 * of one row of the input, 0 when the input is a constant.
 */
extern "C" __global__ void softmax_f32(
    const float *in, float *out, unsigned long long total_lines,
    unsigned long long lines_per_row, unsigned long long in_row,
    unsigned long long len)
{
    /* One block of 256 threads per line. The threads share the largest
     * element and the sum of the exponentials through shared memory. */
    __shared__ float red[256];
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    unsigned long long row = line / lines_per_row;
    unsigned long long offset = (line % lines_per_row) * len;
    const float *xs = in + row * in_row + offset;
    float *ys = out + line * len;
    unsigned int t = threadIdx.x;
    float largest = xs[0];
    for (unsigned long long j = t; j < len; j += blockDim.x) {
        if (xs[j] > largest) {
            largest = xs[j];
        }
    }
    red[t] = largest;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s && red[t + s] > red[t]) {
            red[t] = red[t + s];
        }
        __syncthreads();
    }
    largest = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (unsigned long long j = t; j < len; j += blockDim.x) {
        float e = expf(xs[j] - largest);
        ys[j] = e;
        sum += e;
    }
    red[t] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] += red[t + s];
        }
        __syncthreads();
    }
    float total = red[0];
    for (unsigned long long j = t; j < len; j += blockDim.x) {
        ys[j] = ys[j] / total;
    }
}

/*
 * Element-moving operators on raw bytes, for elements of `esz` bytes. One
 * thread per output element. `total` counts elements of all rows, and
 * `per_row` those of one row; `in_row` and `idx_row` are the elements of one
 * row of the input and the indices, 0 when they are constants.
 */

/* Positions `start..` of an axis: `block` is the output size of one outer
 * index, `in_block` the input size of one outer index, `inner` the product
 * of the sizes after the axis. */
extern "C" __global__ void slice_bytes(
    const unsigned char *in, unsigned char *out, unsigned long long total,
    unsigned long long esz, unsigned long long per_row, unsigned long long in_row,
    unsigned long long block, unsigned long long in_block,
    unsigned long long start_inner)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    unsigned long long outer = pos / block;
    unsigned long long from = row * in_row + outer * in_block + start_inner + pos % block;
    for (unsigned long long b = 0; b < esz; b++) {
        out[i * esz + b] = in[from * esz + b];
    }
}

/* Axis `i` of the output is the input axis with step `strides[i]`. */
extern "C" __global__ void transpose_bytes(
    const unsigned char *in, unsigned char *out, unsigned long long total,
    unsigned long long esz, unsigned long long per_row, unsigned long long in_row,
    unsigned int rank, U32x8 dims, U64x8 strides)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    unsigned long long from = row * in_row;
    #pragma unroll
    for (int k = 7; k >= 0; k--) {
        if (k < (int)rank) {
            from += (pos % dims.v[k]) * strides.v[k];
            pos /= dims.v[k];
        }
    }
    for (unsigned long long b = 0; b < esz; b++) {
        out[i * esz + b] = in[from * esz + b];
    }
}

/* Two inputs joined along an axis. `lhs_block` and `rhs_block` are the sizes
 * of one outer index of each input, which the output joins one after another. */
extern "C" __global__ void concat_bytes(
    const unsigned char *lhs, const unsigned char *rhs, unsigned char *out,
    unsigned long long total, unsigned long long esz, unsigned long long per_row,
    unsigned long long lhs_row, unsigned long long rhs_row,
    unsigned long long lhs_block, unsigned long long rhs_block)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    unsigned long long joined = lhs_block + rhs_block;
    unsigned long long outer = pos / joined;
    unsigned long long r = pos % joined;
    unsigned long long from;
    const unsigned char *source;
    if (r < lhs_block) {
        source = lhs;
        from = row * lhs_row + outer * lhs_block + r;
    } else {
        source = rhs;
        from = row * rhs_row + outer * rhs_block + (r - lhs_block);
    }
    for (unsigned long long b = 0; b < esz; b++) {
        out[i * esz + b] = source[from * esz + b];
    }
}

/* Selects positions of an axis of length `len`, with `inner` elements after
 * it, at the `indices` (u32). `idx_len` is the number of indices of one row. */
extern "C" __global__ void gather_bytes(
    const unsigned char *in, const unsigned int *indices, unsigned char *out,
    unsigned int *fault,
    unsigned long long total, unsigned long long esz, unsigned long long per_row,
    unsigned long long in_row, unsigned long long idx_row, unsigned long long idx_len,
    unsigned long long len, unsigned long long inner)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    unsigned long long k = pos % inner;
    unsigned long long block = pos / inner;
    unsigned long long outer = block / idx_len;
    unsigned long long at = block % idx_len;
    unsigned long long index = indices[row * idx_row + at];
    if (index >= len) {
        /* Reported after the kernel, so that no index is checked on the host. */
        *fault = 1u;
        return;
    }
    unsigned long long from = row * in_row + (outer * len + index) * inner + k;
    for (unsigned long long b = 0; b < esz; b++) {
        out[i * esz + b] = in[from * esz + b];
    }
}

/* Int8 to Float32, one thread per element. */
extern "C" __global__ void dequantize_i8(
    const signed char *in, float *out, unsigned long long total,
    unsigned long long per_row, unsigned long long in_row)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long pos = i % per_row;
    out[i] = (float)in[row * in_row + pos];
}

#define TOP_K_MAX 64

/*
 * The `k` largest elements of each line of `len` Float32 values, one thread
 * per line, in the order of the CPU: larger first, then the lower position,
 * and NaN last. Writes the values and their positions. Positions are added
 * in increasing order, so an element goes after the equal ones before it.
 */
/* Whether value x at position p comes before value y at position q: larger first,
 * equal values by position, and NaN last (two NaNs by position). */
__device__ bool top_k_before(float x, unsigned long long p, float y, unsigned long long q)
{
    bool xn = isnan(x), yn = isnan(y);
    if (xn || yn) {
        if (xn && yn) {
            return p < q;
        }
        return yn;
    }
    if (x != y) {
        return x > y;
    }
    return p < q;
}

/* Whether (x, p) beats (y, q) for the top-1 search, where the flags tell
 * whether each side holds a value at all. */
__device__ bool top1_better(float x, unsigned long long p, bool xh, float y, unsigned long long q, bool yh)
{
    if (!xh) {
        return false;
    }
    if (!yh) {
        return true;
    }
    return top_k_before(x, p, y, q);
}

/*
 * The best element of each line, for k = 1. One block of 256 threads per line:
 * each thread keeps its best, the warps reduce them, then warp 0 reduces the
 * warps. Same order as `top_k_f32`.
 */
extern "C" __global__ void top1_f32(
    const float *in, float *values, unsigned int *positions,
    unsigned long long total_lines, unsigned long long lines_per_row,
    unsigned long long in_row, unsigned long long len)
{
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    unsigned long long row = line / lines_per_row;
    const float *xs = in + row * in_row + (line % lines_per_row) * len;
    float bv = 0.0f;
    unsigned long long bp = 0;
    bool have = false;
    for (unsigned long long p = threadIdx.x; p < len; p += blockDim.x) {
        float x = xs[p];
        if (top1_better(x, p, true, bv, bp, have)) {
            bv = x;
            bp = p;
            have = true;
        }
    }
    __shared__ float wv[32];
    __shared__ unsigned long long wp[32];
    __shared__ bool wh[32];
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        unsigned long long op = __shfl_down_sync(0xffffffffu, bp, o);
        bool oh = __shfl_down_sync(0xffffffffu, have, o);
        if (top1_better(ov, op, oh, bv, bp, have)) {
            bv = ov;
            bp = op;
            have = oh;
        }
    }
    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) {
        wv[warp] = bv;
        wp[warp] = bp;
        wh[warp] = have;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned int nwarps = (blockDim.x + 31) / 32;
        bool h = lane < nwarps && wh[lane];
        bv = h ? wv[lane] : 0.0f;
        bp = h ? wp[lane] : 0;
        have = h;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            unsigned long long op = __shfl_down_sync(0xffffffffu, bp, o);
            bool oh = __shfl_down_sync(0xffffffffu, have, o);
            if (top1_better(ov, op, oh, bv, bp, have)) {
                bv = ov;
                bp = op;
                have = oh;
            }
        }
        if (lane == 0) {
            values[line] = bv;
            positions[line] = (unsigned int)bp;
        }
    }
}

/*
 * The top k of lines of at most 32 elements, one warp per line: each round
 * finds the best element left by a warp reduction and removes it. Same order
 * as `top_k_f32`.
 */
extern "C" __global__ void top_k_small(
    const float *in, float *values, unsigned int *positions,
    unsigned long long total_lines, unsigned long long lines_per_row,
    unsigned long long in_row, unsigned long long len, unsigned long long k)
{
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    unsigned long long row = line / lines_per_row;
    const float *xs = in + row * in_row + (line % lines_per_row) * len;
    unsigned int lane = threadIdx.x;
    bool alive = lane < len;
    float x = alive ? xs[lane] : 0.0f;
    unsigned long long p = lane;
    for (unsigned long long t = 0; t < k; t++) {
        float bv = x;
        unsigned long long bp = p;
        bool have = alive;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, o);
            unsigned long long op = __shfl_down_sync(0xffffffffu, bp, o);
            bool oh = __shfl_down_sync(0xffffffffu, have, o);
            if (top1_better(ov, op, oh, bv, bp, have)) {
                bv = ov;
                bp = op;
                have = oh;
            }
        }
        bv = __shfl_sync(0xffffffffu, bv, 0);
        bp = __shfl_sync(0xffffffffu, bp, 0);
        if (lane == 0) {
            values[line * k + t] = bv;
            positions[line * k + t] = (unsigned int)bp;
        }
        if (alive && p == bp) {
            alive = false;
        }
    }
}

/*
 * One block per line. Each thread keeps the k best of its positions, the
 * positions p = threadIdx.x, threadIdx.x + blockDim.x, ... Thread 0 then picks
 * the k best of the candidates, in order. The shared memory holds, per
 * thread, k values and k positions, and its count. Launched with
 * blockDim.x * k * 8 + blockDim.x * 4 bytes of dynamic shared memory.
 */
extern "C" __global__ void top_k_f32(
    const float *in, float *values, unsigned int *positions,
    unsigned long long total_lines, unsigned long long lines_per_row,
    unsigned long long in_row, unsigned long long len, unsigned long long k)
{
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    extern __shared__ unsigned char smem[];
    float *cv = (float *)smem;
    unsigned int *ci = (unsigned int *)(cv + blockDim.x * k);
    unsigned int *cn = ci + blockDim.x * k;

    unsigned long long row = line / lines_per_row;
    const float *xs = in + row * in_row + (line % lines_per_row) * len;
    unsigned int top[TOP_K_MAX];
    float tv[TOP_K_MAX];
    unsigned long long filled = 0;
    for (unsigned long long p = threadIdx.x; p < len; p += blockDim.x) {
        float x = xs[p];
        unsigned long long t = filled < k ? filled : k;
        while (t > 0 && top_k_before(x, p, tv[t - 1], top[t - 1])) {
            if (t < k) {
                top[t] = top[t - 1];
                tv[t] = tv[t - 1];
            }
            t--;
        }
        if (t < k) {
            top[t] = (unsigned int)p;
            tv[t] = x;
            if (filled < k) {
                filled++;
            }
        }
    }
    cn[threadIdx.x] = (unsigned int)filled;
    for (unsigned long long t = 0; t < filled; t++) {
        cv[threadIdx.x * k + t] = tv[t];
        ci[threadIdx.x * k + t] = top[t];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        unsigned int used[128];
        for (unsigned int j = 0; j < blockDim.x; j++) {
            used[j] = 0;
        }
        for (unsigned long long t = 0; t < k; t++) {
            int best = -1;
            for (unsigned int j = 0; j < blockDim.x; j++) {
                if (used[j] >= cn[j]) {
                    continue;
                }
                if (best < 0 ||
                    top_k_before(cv[j * k + used[j]], ci[j * k + used[j]],
                                 cv[best * k + used[best]], ci[best * k + used[best]])) {
                    best = (int)j;
                }
            }
            values[line * k + t] = cv[best * k + used[best]];
            positions[line * k + t] = ci[best * k + used[best]];
            used[best]++;
        }
    }
}

/* Sum of the 32 lanes of a warp; every lane gets the total. */
__device__ float warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

/*
 * Matrix products with broadcast batch dimensions, Float32, one thread per
 * output element. Output element: row `row` of the batch, batch position
 * `bpos`, and element (r, c) of the result matrix. `a_bs` and `b_bs` are the
 * matrix steps of the batch dimensions of each operand, and `bdims` those of
 * the output batch. When `has_sel` is set, the right matrices are `sel[bo]`
 * of the right operand, where `bo` is the position in the selection.
 */
extern "C" __global__ void matmul_nd_f32(
    const float *a, const float *b, const unsigned int *sel, unsigned int has_sel,
    unsigned long long sel_bound, unsigned int *fault, float *out,
    unsigned long long total, unsigned long long per_row_out,
    unsigned long long result_len, unsigned long long m, unsigned long long n,
    unsigned long long lhs_len, unsigned long long rhs_len,
    unsigned long long a_row, unsigned long long b_row, unsigned long long sel_row,
    unsigned int brank, U64x8 bdims,
    U64x8 a_bs, U64x8 b_bs)
{
    /* One warp per output, so the products of a long row are shared by 32
     * lanes; a block is 32 threads. */
    unsigned long long i = blockIdx.x;
    if (i >= total) {
        return;
    }
    unsigned int lane = threadIdx.x;
    unsigned long long row = i / per_row_out;
    unsigned long long p = i % per_row_out;
    unsigned long long bpos = p / result_len;
    unsigned long long rr = p % result_len;
    unsigned long long r = rr / m;
    unsigned long long c = rr % m;
    unsigned long long ao = 0;
    unsigned long long bo = 0;
    unsigned long long rest = bpos;
    #pragma unroll
    for (int d = 7; d >= 0; d--) {
        if (d < (int)brank) {
            unsigned long long coord = rest % bdims.v[d];
            rest /= bdims.v[d];
            ao += coord * a_bs.v[d];
            bo += coord * b_bs.v[d];
        }
    }
    unsigned long long b_mat = bo;
    if (has_sel) {
        b_mat = sel[row * sel_row + bo];
        if (b_mat >= sel_bound) {
            *fault = 1u;
            return;
        }
    }
    const float *lhs = a + row * a_row + ao * lhs_len + r * n;
    const float *rhs = b + row * b_row + b_mat * rhs_len + c;
    float sum = 0.0f;
    for (unsigned long long k = lane; k < n; k += 32) {
        sum = fmaf(lhs[k], rhs[k * m], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out[i] = sum;
    }
}

/*
 * Batched products of quantized rows (see `quantize`) and 8-bit matrices,
 * one thread per output element, with the same batch rules as
 * `matmul_nd_f32`. `wkind` is 0 for `Int8` matrices, row-major, and 1 for
 * `Q8_0` matrices, stored as runs of 34-byte blocks per column. `a_rows` is
 * the number of quantized rows of one row of the left operand, 0 when it is a
 * constant, and `b_bytes` the bytes of one row of the right operand.
 */
extern "C" __global__ void matmul_nd_quant(
    const signed char *q, const float *scales, const unsigned char *w,
    const unsigned int *sel, unsigned int has_sel, unsigned long long sel_bound,
    unsigned int *fault, unsigned int wkind, float *out,
    unsigned long long total, unsigned long long per_row_out,
    unsigned long long result_len, unsigned long long m, unsigned long long n,
    unsigned long long blocks, unsigned long long r0,
    unsigned long long a_rows, unsigned long long b_bytes, unsigned long long mat_bytes,
    unsigned long long sel_row,
    unsigned int brank, U64x8 bdims,
    U64x8 a_bs, U64x8 b_bs)
{
    /* One warp per output, four warps per block. A warp copies the blocks of
     * its column into shared memory with 16-byte loads, 32 blocks at a time,
     * then each lane multiplies one block. Columns start on a 16-byte boundary
     * when the number of blocks is a multiple of 8; other shapes read the
     * blocks directly. */
    __shared__ __align__(16) unsigned char tile[4][32 * 34];
    unsigned long long i = (unsigned long long)blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= total) {
        return;
    }
    unsigned int lane = threadIdx.x % 32;
    unsigned int warp = threadIdx.x / 32;
    /* Totals fit in 32 bits, so the index arithmetic uses 32-bit divisions. */
    unsigned int i32 = (unsigned int)i;
    unsigned int pro32 = (unsigned int)per_row_out;
    unsigned int res32 = (unsigned int)result_len;
    unsigned int m32 = (unsigned int)m;
    unsigned int row32 = i32 / pro32;
    unsigned int p = i32 - row32 * pro32;
    unsigned int bpos = p / res32;
    unsigned int rr = p - bpos * res32;
    unsigned int r = rr / m32;
    unsigned int c = rr - r * m32;
    unsigned long long row = row32;
    unsigned long long ao = 0;
    unsigned long long bo = 0;
    unsigned int rest = bpos;
    /* Unrolled over the eight batch axes, so that the strides are read from
     * registers rather than from a copy of the parameters in local memory. */
    #pragma unroll
    for (int d = 7; d >= 0; d--) {
        if (d < (int)brank) {
            unsigned int dim = (unsigned int)bdims.v[d];
            unsigned int coord = rest % dim;
            rest /= dim;
            ao += (unsigned long long)coord * a_bs.v[d];
            bo += (unsigned long long)coord * b_bs.v[d];
        }
    }
    unsigned long long b_mat = bo;
    if (has_sel) {
        b_mat = sel[row * sel_row + bo];
        if (b_mat >= sel_bound) {
            *fault = 1u;
            return;
        }
    }
    unsigned long long lr = row * a_rows + ao * r0 + r;
    const signed char *qr = q + lr * n;
    const float *sr = scales + lr * blocks;
    const unsigned char *base = w + row * b_bytes + b_mat * mat_bytes;
    const unsigned char *run = base + c * blocks * 34;
    float acc = 0.0f;
    if (wkind == 1 && blocks % 8 == 0 && ((unsigned long long)run & 15ULL) == 0) {
        unsigned char *t = tile[warp];
        for (unsigned long long cb = 0; cb < blocks; cb += 32) {
            unsigned long long chunk = blocks - cb < 32 ? blocks - cb : 32;
            unsigned long long units = chunk * 34 / 16;
            const uint4 *src = (const uint4 *)(run + cb * 34);
            uint4 *dst = (uint4 *)t;
            for (unsigned long long u = lane; u < units; u += 32) {
                dst[u] = src[u];
            }
            __syncwarp();
            if (lane < chunk) {
                unsigned long long b = cb + lane;
                unsigned long long start = b * GROUP;
                const unsigned char *blk = t + lane * 34;
                float wscale = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
                const int *qw = (const int *)(qr + start);
                const unsigned short *hv = (const unsigned short *)(blk + 2);
                int isum = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    unsigned int v = (unsigned int)hv[2 * j] | ((unsigned int)hv[2 * j + 1] << 16);
                    isum = __dp4a(qw[j], (int)v, isum);
                }
                acc = fmaf((float)isum * wscale, sr[b], acc);
            }
            __syncwarp();
        }
    } else {
        for (unsigned long long b = lane; b < blocks; b += 32) {
            unsigned long long start = b * GROUP;
            unsigned long long end = start + GROUP < n ? start + GROUP : n;
            int isum = 0;
            if (wkind == 0) {
                for (unsigned long long k = start; k < end; k++) {
                    isum += (int)qr[k] * (int)((const signed char *)base)[k * m + c];
                }
                acc = fmaf((float)isum, sr[b], acc);
            } else {
                const unsigned char *blk = run + b * 34;
                float wscale = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
                const int *qw = (const int *)(qr + start);
                int ints = 0;
                for (int j = 0; j < 8; j++) {
                    int v = (int)(unsigned char)blk[2 + 4 * j]
                          | ((int)(unsigned char)blk[3 + 4 * j] << 8)
                          | ((int)(unsigned char)blk[4 + 4 * j] << 16)
                          | ((int)(unsigned char)blk[5 + 4 * j] << 24);
                    ints = __dp4a(qw[j], v, ints);
                }
                acc = fmaf((float)ints * wscale, sr[b], acc);
            }
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[i] = acc;
    }
}

/*
 * Q8_0 to Float32, one thread per element. The matrices are stored as runs of
 * 34-byte blocks, one run per column (see `matmul_q8`). `in_row` is the bytes
 * of one row of the input, `mat_bytes` those of one matrix, and `blocks` the
 * blocks of one column.
 */
extern "C" __global__ void dequantize_q8(
    const unsigned char *in, float *out, unsigned long long total,
    unsigned long long per_row, unsigned long long in_row,
    unsigned long long n, unsigned long long m, unsigned long long blocks,
    unsigned long long mat_bytes)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    unsigned long long row = i / per_row;
    unsigned long long p = i % per_row;
    unsigned long long matrix = p / (n * m);
    unsigned long long rem = p % (n * m);
    unsigned long long ii = rem / m;
    unsigned long long c = rem % m;
    const unsigned char *blk = in + row * in_row + matrix * mat_bytes + (c * blocks + ii / GROUP) * 34;
    float scale = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
    out[i] = scale * (float)((const signed char *)(blk + 2))[ii % GROUP];
}

/* Softmax-weighted sums over blocks, one row per block of the grid in x. For
 * row r, block `part` reads the scores at r * score_row and the values at
 * r * value_row (0 for a shared value), and writes its largest score, the sum of
 * the exponentials of score - largest, and the weighted sum of the values into
 * slot r * parts + part. The n exponentials live in dynamic shared memory. */
extern "C" __global__ void softmax_partial_f32(
    const float *scores, const float *values,
    float *m_out, float *l_out, float *o_out,
    unsigned int part, unsigned int parts, unsigned int n, unsigned int c,
    unsigned long long score_row, unsigned long long value_row)
{
    extern __shared__ float es[];
    __shared__ float red[256];
    unsigned long long row = blockIdx.x;
    const float *xs = scores + row * score_row;
    const float *vs = values + row * value_row;
    unsigned long long slot = row * parts + part;
    unsigned int t = threadIdx.x;
    float largest = -3.402823466e38f;
    for (unsigned int i = t; i < n; i += blockDim.x) {
        largest = fmaxf(largest, xs[i]);
    }
    red[t] = largest;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] = fmaxf(red[t], red[t + s]);
        }
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (unsigned int i = t; i < n; i += blockDim.x) {
        float e = expf(xs[i] - m);
        es[i] = e;
        sum += e;
    }
    red[t] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] += red[t + s];
        }
        __syncthreads();
    }
    float l = red[0];
    for (unsigned int j = t; j < c; j += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int i = 0; i < n; i++) {
            acc += es[i] * vs[(unsigned long long)i * c + j];
        }
        o_out[slot * c + j] = acc;
    }
    if (t == 0) {
        m_out[slot] = m;
        l_out[slot] = l;
    }
}

/* Combines the `parts` slots of each row written by `softmax_partial_f32`.
 * Grid: x covers the c columns, y the rows. */
extern "C" __global__ void softmax_merge_f32(
    const float *m_in, const float *l_in, const float *o_in, float *out,
    unsigned int parts, unsigned int c)
{
    unsigned long long row = blockIdx.y;
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= c) {
        return;
    }
    const float *m = m_in + row * parts;
    const float *l = l_in + row * parts;
    const float *o = o_in + row * parts * c;
    float big = m[0];
    for (unsigned int p = 1; p < parts; p++) {
        big = fmaxf(big, m[p]);
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (unsigned int p = 0; p < parts; p++) {
        float w = expf(m[p] - big);
        total += w * l[p];
        acc += w * o[(unsigned long long)p * c + j];
    }
    out[row * c + j] = acc / total;
}

/*
 * RMS normalization along the last axis: one block of 256 threads per line.
 * The threads sum the squares of the line through shared memory.
 */
extern "C" __global__ void rms_norm_f32(
    const float *in, const float *weight, float *out,
    unsigned long long total_lines, unsigned long long lines_per_row,
    unsigned long long in_row, unsigned long long len, float epsilon)
{
    __shared__ float red[256];
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    unsigned long long row = line / lines_per_row;
    const float *xs = in + row * in_row + (line % lines_per_row) * len;
    float *ys = out + line * len;
    float s = 0.0f;
    for (unsigned long long p = threadIdx.x; p < len; p += blockDim.x) {
        float v = xs[p];
        s += v * v;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float scale = 1.0f / sqrtf(red[0] / (float)len + epsilon);
    for (unsigned long long p = threadIdx.x; p < len; p += blockDim.x) {
        ys[p] = xs[p] * scale * weight[p];
    }
}

/* silu(gate) * up, elementwise, one thread per element. */
extern "C" __global__ void silu_mul_f32(
    const float *gate, const float *up, float *out, unsigned long long total)
{
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    float g = gate[i];
    out[i] = g / (1.0f + expf(-g)) * up[i];
}

/*
 * Rotary embedding, one thread per pair of adjacent values. Pair p is
 * (a, b) at elements 2p and 2p + 1; its token is (p / half) % tokens, and its
 * angle is the pair i = p % half of that token.
 */
extern "C" __global__ void rope_f32(
    const float *in, const float *cos, const float *sin, float *out,
    unsigned long long total_pairs, unsigned long long tokens, unsigned long long half)
{
    unsigned long long p = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (p >= total_pairs) {
        return;
    }
    unsigned long long i = p % half;
    unsigned long long t = (p / half) % tokens;
    float c = cos[t * half + i];
    float s = sin[t * half + i];
    float a = in[2 * p];
    float b = in[2 * p + 1];
    out[2 * p] = a * c + b * (-s);
    out[2 * p + 1] = b * c + a * s;
}

/* The lengths of up to eight blocks, passed by value. */
struct AttentionLens {
    unsigned long long v[8];
};

/* Element `b` of the lengths and of the block pointers, read with constant
 * indices only, so that they stay in registers. */
__device__ unsigned long long attention_len(const struct AttentionLens &l, unsigned long long b)
{
    unsigned long long v = 0;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (b == (unsigned long long)k) {
            v = l.v[k];
        }
    }
    return v;
}

__device__ const float *attention_ptr(unsigned long long b,
    const float *p0, const float *p1, const float *p2, const float *p3,
    const float *p4, const float *p5, const float *p6, const float *p7)
{
    const float *ps[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    const float *v = p0;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (b == (unsigned long long)k) {
            v = ps[k];
        }
    }
    return v;
}

/*
 * Attention over blocks, one block of 128 threads per line of the query (a
 * head, a group and a token). The threads store the scores of the line in shared
 * memory, in the order of the positions, then take the softmax of them, and
 * then sum the values, one thread per element of the head. The query is not
 * scaled. Row strides: the query and the output have `lines_per_row` lines
 * per row, the keys and values of block b have `kv_heads * len_b * head`
 * elements per row, and the mask has `mask_row` elements per row (0 when it is
 * shared).
 */
extern "C" __global__ void attention_f32(
    const float *q, const float *mask, float *out,
    const float *k0, const float *k1, const float *k2, const float *k3,
    const float *k4, const float *k5, const float *k6, const float *k7,
    const float *v0, const float *v1, const float *v2, const float *v3,
    const float *v4, const float *v5, const float *v6, const float *v7,
    struct AttentionLens lens, unsigned long long blocks,
    unsigned long long kv_heads, unsigned long long groups, unsigned long long tokens,
    unsigned long long head, unsigned long long positions, unsigned long long mask_row,
    unsigned long long lines_per_row, unsigned long long total_lines)
{
    unsigned long long line = blockIdx.x;
    if (line >= total_lines) {
        return;
    }
    unsigned long long r = line / lines_per_row;
    unsigned long long lp = line % lines_per_row;
    unsigned long long h = lp / (groups * tokens);
    unsigned long long t = lp % tokens;
    const float *qv = q + r * lines_per_row * head + lp * head;
    float *ov = out + r * lines_per_row * head + lp * head;
    const float *mrow = mask + r * mask_row + t * positions;

    extern __shared__ float scores[];
    __shared__ float red[128];

    float local_max = -INFINITY;
    for (unsigned long long pos = threadIdx.x; pos < positions; pos += blockDim.x) {
        unsigned long long b = 0, j = pos;
        while (b + 1 < blocks && j >= attention_len(lens, b)) {
            j -= attention_len(lens, b);
            b++;
        }
        unsigned long long len = attention_len(lens, b);
        const float *kv = attention_ptr(b, k0, k1, k2, k3, k4, k5, k6, k7) + r * (kv_heads * len * head) + (h * len + j) * head;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head; d++) {
            dot += qv[d] * kv[d];
        }
        float s = dot + mrow[pos];
        scores[pos] = s;
        if (s > local_max) {
            local_max = s;
        }
    }
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && red[threadIdx.x + stride] > red[threadIdx.x]) {
            red[threadIdx.x] = red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float largest = red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (unsigned long long pos = threadIdx.x; pos < positions; pos += blockDim.x) {
        float e = expf(scores[pos] - largest);
        scores[pos] = e;
        local_sum += e;
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float sum = red[0];
    __syncthreads();

    for (unsigned long long d = threadIdx.x; d < head; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned long long pos = 0; pos < positions; pos++) {
            unsigned long long b = 0, j = pos;
            while (b + 1 < blocks && j >= attention_len(lens, b)) {
                j -= attention_len(lens, b);
                b++;
            }
            unsigned long long len = attention_len(lens, b);
            const float *vv = attention_ptr(b, v0, v1, v2, v3, v4, v5, v6, v7) + r * (kv_heads * len * head) + (h * len + j) * head;
            acc += scores[pos] * vv[d];
        }
        ov[d] = acc / sum;
    }
}

/*
 * Copies the first `count` rows of each head of `src`, shaped [heads, src_rows,
 * head], into `dst`, shaped [heads, dst_rows, head], from row `offset` on.
 * One thread per element copied.
 */
extern "C" __global__ void copy_rows_f32(
    const float *src, float *dst, unsigned long long heads,
    unsigned long long src_rows, unsigned long long dst_rows,
    unsigned long long offset, unsigned long long head, unsigned long long count)
{
    unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long total = heads * count * head;
    if (idx >= total) {
        return;
    }
    unsigned long long d = idx % head;
    unsigned long long t = (idx / head) % count;
    unsigned long long h = idx / (head * count);
    dst[(h * dst_rows + offset + t) * head + d] = src[(h * src_rows + t) * head + d];
}
