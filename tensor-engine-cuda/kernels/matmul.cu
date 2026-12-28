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

// Split the dot product across eight warps. A warp reads adjacent
// columns, including when a single token uses the entire vocabulary.
__device__ __forceinline__ void vector_product(
    const float *x, const float *w, float *out, unsigned int k, unsigned int n)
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
                weights[j] = w[(i + j*8) * n + col];
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                sum = fmaf(x[i + j*8], weights[j], sum);
        }
        for (; i < k; i += 8)
            sum = fmaf(x[i], w[i * n + col], sum);
    }
    __shared__ float sums[8][32];
    sums[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y == 0 && col < n) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) sum += sums[i][threadIdx.x];
        out[col] = sum;
    }
}

extern "C" __global__ void gemv_f32(
    const float *x, const float *w, float *out, unsigned int k, unsigned int n)
{
    vector_product(x, w, out, k, n);
}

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
