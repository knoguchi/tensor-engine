// Products with 8-bit weights. Compiled without fast math.
//
// The left operand is rounded to 8 bits in groups of 32 values. A group gives
// an integer sum, which is multiplied by the scales and added in order, as on
// the CPU.

/// Consecutive values of the left operand with one scale.
#define GROUP 32

/// Arguments of all kernels. `groups` is for one row. The rows of the output
/// use `stored` rows of the left operand: `repeat` consecutive ones use the
/// same, or they start again after `period`, if it is not 0.
struct Bytes {
    uint stored, rows, k, m, groups, matrices, repeat, period, accumulate;
};

inline uint stored_row(constant Bytes &p, uint row)
{
    return p.period == 0 ? row / p.repeat : row % p.period;
}

/// The scale of a block of Q8_0: a half-precision number, then 32 values.
inline float block_scale(device const uchar *block)
{
    return float(as_type<half>(ushort(ushort(block[0]) | ushort(block[1]) << 8)));
}

/// Rounds one group of up to 32 values of the left operand to 8 bits, as the
/// CPU does: the scale is max|x| / 127, and values are rounded to the nearest
/// integer with ties to even. A group with NaN or infinity gets a NaN scale,
/// and an all-zero group gets scale 0.
kernel void quantize(
    device const float *x [[buffer(0)]],
    device char *q [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant Bytes &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    uint r = idx / p.groups;
    uint b = idx % p.groups;
    uint start = b * GROUP;
    uint end = min(p.k, start + GROUP);
    device const float *xs = x + ulong(r) * p.k;
    device char *qs = q + ulong(r) * p.k;

    float maxabs = 0.0f;
    bool finite = true;
    for (uint i = start; i < end; i++) {
        float v = xs[i];
        finite = finite && isfinite(v);
        maxabs = max(maxabs, fabs(v));
    }
    if (!finite) {
        scales[idx] = as_type<float>(0x7fc00000u);
        for (uint i = start; i < end; i++) qs[i] = 0;
        return;
    }
    if (maxabs == 0.0f) {
        scales[idx] = 0.0f;
        for (uint i = start; i < end; i++) qs[i] = 0;
        return;
    }
    float s = maxabs / 127.0f;
    // The same expression as on the CPU, or ties round differently.
    float inv = 127.0f / maxabs;
    for (uint i = start; i < end; i++) {
        // A subnormal scale has no finite reciprocal. Dividing by the scale
        // then saturates the largest values, which is the right result.
        float v = isfinite(inv) ? rint(xs[i] * inv) : rint(xs[i] / s);
        qs[i] = char(clamp(v, -127.0f, 127.0f));
    }
    scales[idx] = s;
}

/// The matrix for `row`: `indices` selects one if `matrices` is not 0. Null if
/// there is none.
inline device const uchar *matrix_of(
    device const uchar *w, device const uint *indices, device atomic_uint &invalid,
    constant Bytes &p, uint row, uint column_bytes)
{
    if (p.matrices == 0) return w;
    const uint matrix = indices[row];
    if (matrix < p.matrices) return w + ulong(matrix) * p.m * column_bytes;
    atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
    return nullptr;
}

/// For few rows and row-major weights. One thread for each element of the
/// result, so that adjacent threads read adjacent weights.
kernel void rows_i8(
    device const char *q [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const uint *indices [[buffer(4)]],
    device atomic_uint &invalid [[buffer(5)]],
    constant Bytes &p [[buffer(6)]],
    uint2 at [[thread_position_in_grid]])
{
    const uint row = at.y, column = at.x, stored = stored_row(p, row);
    device const char *values = (device const char *)matrix_of(w, indices, invalid, p, row, p.k);
    if (values == nullptr) return;
    values += column;
    q += ulong(stored) * p.k;
    scales += ulong(stored) * p.groups;
    float total = 0.0f;
    for (uint index = 0; index < p.groups; index++) {
        const uint start = index * GROUP;
        int sum = 0;
        if (start + GROUP <= p.k) {
            // A full group needs no bounds checks, so the loop unrolls.
            #pragma unroll
            for (uint i = 0; i < GROUP; i++) sum += int(q[start + i]) * int(values[ulong(start + i) * p.m]);
        } else {
            for (uint i = start; i < p.k; i++) sum += int(q[i]) * int(values[ulong(i) * p.m]);
        }
        total = fma(float(sum), scales[index], total);
    }
    const ulong index = ulong(row) * p.m + column;
    out[index] = p.accumulate ? out[index] + total : total;
}

/// For few rows and blocks of Q8_0. Each SIMD group computes one group of the
/// left operand for as many adjacent columns as it has threads, and the first
/// one adds them in order.
kernel void rows_q8(
    device const char *q [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const uint *indices [[buffer(4)]],
    device atomic_uint &invalid [[buffer(5)]],
    constant Bytes &p [[buffer(6)]],
    uint position [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]])
{
    threadgroup float sums[256];
    const uint blocks = (p.m + lanes - 1) / lanes;
    const uint row = position / blocks, column = position % blocks * lanes + lane;
    const uint stored = stored_row(p, row);
    w = matrix_of(w, indices, invalid, p, row, p.groups * 34);
    if (w == nullptr) return;
    q += ulong(stored) * p.k;
    scales += ulong(stored) * p.groups;
    float total = 0.0f;
    for (uint first = 0; first < p.groups; first += simds) {
        const uint index = first + simd;
        float product = 0.0f;
        if (index < p.groups && column < p.m) {
            device const uchar *block = w + (ulong(column) * p.groups + index) * 34;
            device const char *values = (device const char *)(block + 2);
            int sum = 0;
            #pragma unroll
            for (uint i = 0; i < GROUP; i++) sum += int(q[index * GROUP + i]) * int(values[i]);
            product = float(sum) * block_scale(block);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[simd * lanes + lane] = product;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            for (uint i = 0; i < simds && first + i < p.groups; i++)
                total = fma(sums[i * lanes + lane], scales[first + i], total);
        }
    }
    if (simd == 0 && column < p.m) {
        const ulong index = ulong(row) * p.m + column;
        out[index] = p.accumulate ? out[index] + total : total;
    }
}

#define ROWS 32
#define COLUMNS 64

/// A threadgroup of 8 SIMD groups of 32 threads computes 32 x 64 elements, and
/// each SIMD group 16 x 16 of them. They share the converted values of one
/// group. Its sums are exact, because they are integers below 2^24. The scales
/// are in diagonal matrices, so only one product of each element is not 0.
template <bool is_q8>
kernel void tiles_8bit(
    device const char *q [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const uchar *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Bytes &p [[buffer(4)]],
    uint position [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float left[ROWS * GROUP], right[GROUP * COLUMNS];
    threadgroup float row_scales[ROWS * 8], column_scales[COLUMNS * 8];
    const uint t = simd * 32 + lane, blocks = (p.m + COLUMNS - 1) / COLUMNS;
    const uint row = position / blocks * ROWS, column = position % blocks * COLUMNS;
    const uint rows = min(uint(ROWS), p.rows - row), columns = min(uint(COLUMNS), p.m - column);
    const uint first_row = simd / 4 * 16, first_column = simd % 4 * 16;

    // This thread copies four elements of the left matrix.
    const uint left_row = t / 8, left_column = t % 8 * 4;
    const bool has_row = left_row < rows;
    const uint stored = has_row ? stored_row(p, row + left_row) : 0;
    q += ulong(stored) * p.k + left_column;
    scales += ulong(stored) * p.groups;
    const bool is_row_scale = has_row && left_row % 8 == t % 8;

    simdgroup_float8x8 total[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) total[i][j] = simdgroup_float8x8(0.0f);
    for (uint index = 0; index < p.groups; index++) {
        const uint start = index * GROUP, count = min(uint(GROUP), p.k - start);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; i++)
            left[left_row * GROUP + left_column + i] =
                has_row && left_column + i < count ? float(q[start + i]) : 0.0f;
        row_scales[t] = is_row_scale ? scales[index] : 0.0f;
        for (uint part = t; part < 512; part += 256) {
            if (is_q8) {
                // Four values of a column, and one of its scales.
                const uint x = part % COLUMNS, y = part / COLUMNS * 4;
                device const uchar *block = w + (ulong(column + x) * p.groups + index) * 34;
                const bool has_column = x < columns;
                for (uint i = 0; i < 4; i++)
                    right[(y + i) * COLUMNS + x] =
                        has_column ? float(((device const char *)block)[2 + y + i]) : 0.0f;
                column_scales[x * 8 + part / COLUMNS] =
                    has_column && x % 8 == part / COLUMNS ? block_scale(block) : 0.0f;
            } else {
                const uint x = part % 16 * 4, y = part / 16;
                device const char *values = (device const char *)w + ulong(start + y) * p.m + column + x;
                for (uint i = 0; i < 4; i++)
                    right[y * COLUMNS + x + i] = y < count && x + i < columns ? float(values[i]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sums[2][2];
        for (uint k = 0; k < GROUP; k += 8) {
            simdgroup_float8x8 x[2], y[2];
            for (uint i = 0; i < 2; i++) {
                simdgroup_load(x[i], left + (first_row + i * 8) * GROUP + k, GROUP);
                simdgroup_load(y[i], right + k * COLUMNS + first_column + i * 8, COLUMNS);
            }
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) {
                    if (k == 0) simdgroup_multiply(sums[i][j], x[i], y[j]);
                    else simdgroup_multiply_accumulate(sums[i][j], x[i], y[j], sums[i][j]);
                }
        }
        for (uint i = 0; i < 2; i++) {
            simdgroup_float8x8 scale;
            simdgroup_load(scale, row_scales + (first_row + i * 8) * 8, 8);
            for (uint j = 0; j < 2; j++) {
                if (is_q8) {
                    simdgroup_float8x8 weight;
                    simdgroup_load(weight, column_scales + (first_column + j * 8) * 8, 8);
                    simdgroup_multiply(sums[i][j], sums[i][j], weight);
                }
                simdgroup_multiply_accumulate(total[i][j], scale, sums[i][j], total[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(
                total[i][j], right + (first_row + i * 8) * COLUMNS + first_column + j * 8, COLUMNS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out += ulong(row) * p.m + column;
    for (uint i = t; i < ROWS * COLUMNS; i += 256) {
        const uint y = i / COLUMNS, x = i % COLUMNS;
        if (y < rows && x < columns) {
            const ulong index = ulong(y) * p.m + x;
            out[index] = p.accumulate ? out[index] + right[i] : right[i];
        }
    }
}

#define TILES_8BIT \
    device const char *, device const float *, device const uchar *, device float *, constant Bytes &, \
    uint, uint, uint
template [[host_name("tiles_i8")]] kernel void tiles_8bit<false>(TILES_8BIT);
template [[host_name("tiles_q8")]] kernel void tiles_8bit<true>(TILES_8BIT);

kernel void dequantize_q8(
    device const uchar *weights [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint *p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    const uint n = p[0], m = p[1], x = i % p[2];
    const uint column = x / (n * m) * m + x % m;
    const uint index = column * n + x / m % n;
    device const uchar *block = weights + ulong(index / 32) * 34;
    out[i] = block_scale(block) * char(block[2 + index % 32]);
}
