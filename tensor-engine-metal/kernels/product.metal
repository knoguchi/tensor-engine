// Products of Float32 matrices that are not computed by Metal Performance
// Shaders.

/// `[rows, k] x [k, m]` for each position of `batch`. If `period` is not 0,
/// the left matrix has that many rows, which repeat.
struct Product {
    Strided batch;
    uint rows, k, m, period;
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
    a += start.x + ulong(p.period == 0 ? at.y : at.y % p.period) * p.k;
    b += start.y + at.x;
    float sum = 0.0f;
    #pragma unroll 8
    for (uint i = 0; i < p.k; i++) sum = fma(a[i], b[ulong(i) * p.m], sum);
    out[(ulong(at.z) * p.rows + at.y) * p.m + at.x] = sum;
}
