// A transposed left matrix cannot be flattened into adjacent batches.
// Reuse panels across up to four SIMD matrix products on each axis.
template<uint H, uint W>
inline void multiply_tile(device const float *a, device const float *b, device float *out,
                          constant Product &p, uint batch, uint first, uint start_col,
                          threadgroup float *edge, uint lane) {
    // Slide the final tile inward to keep the inner loop free of edge
    // checks. Write only the part that belongs to this tile.
    const uint r = min(first, p.rows - H*8), c = min(start_col, p.m - W*8);
    const ulong3 start = locate(p.batch, batch);
    a += start.x;
    b += start.y;
    out += ulong(batch) * p.rows * p.m;
    simdgroup_float8x8 acc[H][W];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < H; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);
    const uint full = p.k / 8 * 8;
    for (uint k = 0; k < full; k += 8) {
        simdgroup_float8x8 x[H], y[W];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < H; ++i) {
            simdgroup_load(x[i], a + ulong(k)*p.rows + r+i*8, p.rows, ulong2(0), true);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < W; ++i) {
            if (p.right)
                simdgroup_load(y[i], b + ulong(c+i*8)*p.k + k, p.k, ulong2(0), true);
            else
                simdgroup_load(y[i], b + ulong(k)*p.m + c+i*8, p.m);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < H; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W; ++j)
                simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    if (full < p.k) {
        // Stage the short K panel once for both operands. Each SIMD
        // group owns its scratch and only needs one producer barrier.
        threadgroup float *rhs = edge + H*64;
        for (uint t = lane; t < H*64; t += 32) {
            const uint k = full + t/(H*8);
            edge[t] = k < p.k ? a[ulong(k)*p.rows + r + t%(H*8)] : 0.0f;
        }
        for (uint t = lane; t < W*64; t += 32) {
            const uint k = full + t/(W*8), col = c + t%(W*8);
            rhs[t] = k < p.k ? b[p.right ? ulong(col)*p.k + k : ulong(k)*p.m + col] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 x[H], y[W];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < H; ++i)
            simdgroup_load(x[i], edge + i*8, H*8, ulong2(0), true);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W; ++j)
            simdgroup_load(y[j], rhs + j*8, W*8);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < H; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < W; ++j)
                simdgroup_multiply_accumulate(acc[i][j], x[i], y[j], acc[i][j]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < H; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < W; ++j) {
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

template <uint D>
kernel void transpose_product(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Product &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[8][2*D*64];
    threadgroup float *edge = scratch[simd];
    const uint tile = group * 8 + simd;
    constexpr uint side = D * 8;
    const uint across = (p.m + side - 1) / side, down = (p.rows + side - 1) / side;
    // Group batches at the same output coordinates. This keeps thin
    // boundary strips together and reuses broadcast right panels.
    const uint batch = tile % p.batch.count;
    const uint pos = tile / p.batch.count;
    if (pos / across >= down) return;
    const uint row = pos / across * side, col = pos % across * side;
    if (D == 4 && p.m - col <= 8)
        multiply_tile<D,1>(a,b,out,p,batch,row,col,edge,lane);
    else if (D == 4 && p.rows - row <= 8)
        multiply_tile<1,D>(a,b,out,p,batch,row,col,edge,lane);
    else
        multiply_tile<D,D>(a,b,out,p,batch,row,col,edge,lane);
}

template [[host_name("transpose_product")]] kernel void transpose_product<2>(
    device const float *, device const float *, device float *, constant Product &, uint, uint, uint);
template [[host_name("transpose_wide")]] kernel void transpose_product<4>(
    device const float *, device const float *, device float *, constant Product &, uint, uint, uint);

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

kernel void grouped_rows_simd(
    device const float *x [[buffer(0)]], device const float *bank [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]],
    device atomic_uint &invalid [[buffer(4)]], constant uint *p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const uint matrices = p[0], choices = p[1], k = p[2], n = p[3];
    const uint broadcast = p[4], pairs = p[5], tiles = (n-1)/32+1;
    const uint tile = block % tiles, group = (block / tiles) % matrices;
    const uint first = block / tiles / matrices * 32;

    threadgroup uint selected[32], ranks[32], count;
    gather_routes(ids, out, invalid, first, pairs, group, matrices, tile, n, tid, selected, ranks, count);

    // Each SIMD group handles a disjoint K stripe of an 8 x 32 tile.
    threadgroup float scratch[8][256];
    uint warp = tid / 32, lane = tid % 32;
    threadgroup float *part = scratch[warp];
    for (uint start = 0; start < count; start += 8) {
        uint rows = min(count-start, 8u);
        simdgroup_float8x8 acc[4];
        for (uint j=0; j<4; ++j) acc[j] = simdgroup_float8x8(0.0f);
        uint a = ranks[start + min(lane/8, rows-1)];
        uint b = ranks[start + min(4+lane/8, rows-1)];
        ulong left = ulong(broadcast ? a/choices : a)*k + lane%8;
        ulong right = ulong(broadcast ? b/choices : b)*k + lane%8;
        for (ulong i = warp*8; i < k; i += 64) {
            part[lane] = x[left+i];
            part[lane+32] = x[right+i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 lhs;
            simdgroup_load(lhs,part,8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint j=0; j<4; ++j) {
                simdgroup_float8x8 rhs;
                simdgroup_load(rhs,bank+(ulong(group)*k+i)*n+tile*32+j*8,n);
                simdgroup_multiply_accumulate(acc[j],lhs,rhs,acc[j]);
            }
        }
        for (uint j=0; j<4; ++j) simdgroup_store(acc[j],part+j*8,32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp<rows) {
            float v = scratch[0][tid];
            for (uint j=1; j<8; ++j) v += scratch[j][tid];
            out[ulong(ranks[start+warp])*n+tile*32+lane] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
