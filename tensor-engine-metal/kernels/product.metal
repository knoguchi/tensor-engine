// Products of Float32 matrices that are not computed by Metal Performance
// Shaders.

/// `[rows, k] x [k, m]` for each position of `batch`. If `period` is not 0,
/// the left matrix has that many rows, which repeat.
struct Product {
    Strided batch;
    uint rows, k, m, period;
    uint left, right;
};

/// One thread for each element of the result.
kernel void product_elements(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Product &p [[buffer(3)]],
    uint3 at [[thread_position_in_grid]])
{
    ulong3 start = locate(p.batch, at.z);
    const ulong row = p.period == 0 ? at.y : at.y % p.period;
    a += start.x + (p.left ? row : row * p.k);
    b += start.y + (p.right ? ulong(at.x) * p.k : at.x);
    const ulong da = p.left ? p.rows : 1, db = p.right ? 1 : p.m;
    float sum = 0.0f;
    #pragma unroll 8
    for (uint i = 0; i < p.k; i++) sum = fma(a[ulong(i) * da], b[ulong(i) * db], sum);
    out[(ulong(at.z) * p.rows + at.y) * p.m + at.x] = sum;
}

/// A SIMD group reduces one row of a matrix-vector product. Adjacent
/// lanes read adjacent elements, including for unaligned strided views.
kernel void product_vector(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Product &p [[buffer(3)]],
    uint3 at [[thread_position_in_grid]],
    uint lanes [[threads_per_simdgroup]])
{
    ulong3 start = locate(p.batch, at.z);
    a += start.x + ulong(p.period == 0 ? at.y : at.y % p.period) * p.k;
    b += start.y;
    float sum = 0.0f;
    // Issue independent reads ahead of the four dependent FMAs. Keep
    // adjacent lanes contiguous and preserve the original accumulation order.
    ulong i = at.x;
    for (; i + 3 * lanes < p.k; i += 4 * lanes) {
        float4 a4 = float4(a[i], a[i + lanes], a[i + 2 * lanes], a[i + 3 * lanes]);
        float4 b4 = float4(b[i], b[i + lanes], b[i + 2 * lanes], b[i + 3 * lanes]);
        sum = fma(a4.x, b4.x, sum);
        sum = fma(a4.y, b4.y, sum);
        sum = fma(a4.z, b4.z, sum);
        sum = fma(a4.w, b4.w, sum);
    }
    for (; i < p.k; i += lanes) sum = fma(a[i], b[i], sum);
    sum = simd_sum(sum);
    if (at.x == 0) out[ulong(at.z) * p.rows + at.y] = sum;
}

// Compact a byte range that cannot be bound at a word-aligned offset.
kernel void copy_slice(device const uchar *src [[buffer(0)]],
                       device uchar *dst [[buffer(1)]],
                       constant ulong &start [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    dst[i] = src[start + i];
}

struct SliceUpdate {
    uint count, pitch, start, width, unit, inplace;
};

kernel void resident_update(device const uchar *base [[buffer(0)]],
                            device const uchar *patch [[buffer(1)]],
                            device uchar *out [[buffer(2)]],
                            constant SliceUpdate &p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    uint dst = i, src = i;
    device const uchar *input = patch;
    // A single contiguous span needs no per-lane division.
    if (p.inplace && p.count == p.width) {
        dst = p.start + i;
    } else if (!p.inplace && p.count == p.pitch) {
        if (i >= p.start && i - p.start < p.width)
            src = i - p.start;
        else
            input = base;
    } else if (p.inplace) {
        dst = (i / p.width) * p.pitch + p.start + i % p.width;
    } else {
        uint col = i % p.pitch;
        if (col >= p.start && col - p.start < p.width)
            src = (i / p.pitch) * p.width + col - p.start;
        else
            input = base;
    }
    if (p.unit == 4)
        ((device uint *)out)[dst] = ((device const uint *)input)[src];
    else
        out[dst] = input[src];
}
