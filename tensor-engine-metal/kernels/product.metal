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

// A sparse bank or single token does not benefit from scanning every
// matrix. Eight stripes accumulate 32 adjacent columns for one route.
kernel void selected_rows_f32(
    device const float *x [[buffer(0)]], device const float *bank [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device float *out [[buffer(3)]],
    device atomic_uint &invalid [[buffer(4)]], constant uint *p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const uint matrices = p[0], choices = p[1], k = p[2], n = p[3];
    const uint tiles = (n - 1) / 32 + 1;
    const uint pair = block / tiles, group = ids[pair], lane = tid % 32;
    const uint col = block % tiles * 32 + lane;
    if (group >= matrices) {
        if (tid == 0) atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        if (tid < 32 && col < n) out[ulong(pair) * n + col] = 0;
        return;
    }
    threadgroup float partials[256];
    const ulong base = ulong(p[4] ? pair / choices : pair) * k;
    float sum = 0.0f;
    if (col < n) {
        for (ulong j = tid / 32; j < k; j += 8)
            sum += x[base + j] * bank[(ulong(group) * k + j) * n + col];
    }
    partials[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32 && col < n) {
        for (uint i = 1; i < 8; ++i) sum += partials[lane + i * 32];
        out[ulong(pair) * n + col] = sum;
    }
}

inline void gather_routes(device const uint *ids, device float *out, device atomic_uint &invalid,
                          uint first, uint pairs, uint group, uint matrices, uint tile, uint n,
                          uint tid, threadgroup uint *selected, threadgroup uint *ranks,
                          threadgroup uint &count) {
    // Each block handles one matrix and a disjoint window of routes.
    // Compact matching rows locally and scatter back to the original IDs.

    uint slot = first + tid;
    if (tid < 32 && slot < pairs) {
        uint id = ids[slot];
        selected[tid] = id;
        if (id >= matrices && group == 0) {
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
            for (ulong c = tile * 32; c < n && c - tile * 32 < 32; ++c)
                out[ulong(slot) * n + c] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint used = 0;
        for (uint i = 0; i < min(32u, pairs - first); ++i)
            if (selected[i] == group) ranks[used++] = first + i;
        count = used;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void grouped_rows_f32(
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
    threadgroup float partials[4][256];
    const uint lane = tid % 32, stripe = tid / 32, col = tile * 32 + lane;
    for (uint start = 0; start < count; start += 4) {
        uint rows = min(count-start, 4u);
        ulong base[4];
        #pragma unroll
        for (uint r=0; r<4; ++r) {
            uint rank = ranks[start + min(r, rows-1)];
            base[r] = ulong(broadcast ? rank / choices : rank) * k;
        }
        float sums[4] = {};
        if (col < n) {
            // Reuse each weight across four rows. Duplicate the last
            // valid row in a short tile and suppress its extra stores.
            #pragma unroll 4
            for (ulong j = stripe; j < k; j += 8) {
                float weight = bank[(ulong(group)*k+j)*n+col];
                #pragma unroll
                for (uint r=0; r<4; ++r) sums[r] += x[base[r]+j] * weight;
            }
        }
        for (uint r=0; r<4; ++r) partials[r][tid] = sums[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (stripe < rows && col < n) {
            float sum = partials[stripe][lane];
            #pragma unroll
            for (uint i=1; i<8; ++i) sum += partials[stripe][lane+32*i];
            out[ulong(ranks[start+stripe])*n+col] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
