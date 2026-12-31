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
