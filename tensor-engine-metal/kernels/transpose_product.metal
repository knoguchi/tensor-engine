// A transposed left matrix cannot be flattened into the adjacent batches.
// Each SIMD group multiplies one 16 x 16 output tile. Read complete blocks
// directly, staging only partial 8 x 8 blocks in private SIMD-group slices.
inline simdgroup_float8x8 load_tail(device const float *src, uint rows, uint cols,
                                    uint r, uint c, bool transposed,
                                    threadgroup float *edge, uint lane) {
    simdgroup_float8x8 block;
    const ulong stride = transposed ? rows : cols;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
        const uint y = r + i / 8, x = c + i % 8;
        edge[i] = y < rows && x < cols
            ? src[transposed ? x * stride + y : y * stride + x] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(block, edge, 8);
    return block;
}

kernel void transpose_product(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Product &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8][64];
    threadgroup float *edge = scratch[simd];
    const uint tile = group * 8 + simd;
    const uint across = (p.m + 15) / 16, down = (p.rows + 15) / 16;
    const uint batch = tile / across / down;
    if (batch >= p.batch.count) return;
    // Slide the final tile inward to keep the inner loop free of edge
    // checks. Write only the part that belongs to this tile.
    const uint first = tile / across % down * 16, start_col = tile % across * 16;
    const uint r = min(first, p.rows - 16), c = min(start_col, p.m - 16);
    const ulong3 start = locate(p.batch, batch);
    a += start.x;
    b += start.y;
    out += ulong(batch) * p.rows * p.m;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);
    const uint full = p.k / 8 * 8;
    for (uint k = 0; k < full; k += 8) {
        simdgroup_float8x8 x[2], y[2];
        for (uint i = 0; i < 2; ++i) {
            simdgroup_load(x[i], a + ulong(k)*p.rows + r+i*8, p.rows, ulong2(0), true);
            if (p.right)
                simdgroup_load(y[i], b + ulong(c+i*8)*p.k + k, p.k, ulong2(0), true);
            else
                simdgroup_load(y[i], b + ulong(k)*p.m + c+i*8, p.m);
        }
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    if (full < p.k) {
        const uint k = full;
        simdgroup_float8x8 x[2], y[2];
        for (uint i = 0; i < 2; ++i) {
            x[i] = load_tail(a, p.rows, p.k, r + i*8, k, true, edge, lane);
            y[i] = load_tail(b, p.k, p.m, k, c + i*8, p.right, edge, lane);
        }
        for (uint i = 0; i < 2; ++i)
            for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) {
            const uint row = r + i*8, col = c + j*8;
            if (row + 8 <= first || col + 8 <= start_col) continue;
            if (row >= first && col >= start_col) {
                simdgroup_store(acc[i][j], out + ulong(row)*p.m + col, p.m);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(acc[i][j], edge, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint t = lane; t < 64; t += 32)
                    if (row + t/8 >= first && col + t%8 >= start_col)
                        out[ulong(row + t/8)*p.m + col + t%8] = edge[t];
            }
        }
}

// Full tiles reuse each panel across four 8x8 products. No scratch or
// barriers are needed when all three dimensions cover complete blocks.
kernel void transpose_full(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Product &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    const uint tile = group * 8 + simd;
    const uint across = p.m / 32, down = p.rows / 32;
    const uint batch = tile / across / down;
    if (batch >= p.batch.count) return;
    const uint r = tile / across % down * 32, c = tile % across * 32;
    const ulong3 start = locate(p.batch, batch);
    a += start.x + r;
    b += start.y + (p.right ? ulong(c)*p.k : c);
    out += (ulong(batch)*p.rows + r)*p.m + c;
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k = 0; k < p.k; k += 8) {
        simdgroup_float8x8 x[4], y[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(x[i], a + ulong(k)*p.rows + i*8, p.rows, ulong2(0), true);
            if (p.right)
                simdgroup_load(y[i], b + ulong(i*8)*p.k + k, p.k, ulong2(0), true);
            else
                simdgroup_load(y[i], b + ulong(k)*p.m + i*8, p.m);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + ulong(i*8)*p.m + j*8, p.m);
}
