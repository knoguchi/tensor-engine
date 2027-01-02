// Products of Float32 matrices that are not computed by Metal Performance
// Shaders.

/// `[rows, k] x [k, m]` for each position of `batch`. If `period` is not 0,
/// the left matrix has that many rows, which repeat.
struct Product {
    Strided batch;
    uint rows, k, m, period;
    uint left, right, accumulate;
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
    const ulong index = (ulong(at.z) * p.rows + at.y) * p.m + at.x;
    out[index] = p.accumulate ? out[index] + sum : sum;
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
    if (at.x == 0) {
        const ulong index = ulong(at.z) * p.rows + at.y;
        out[index] = p.accumulate ? out[index] + sum : sum;
    }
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

// One group ranks all routes in ascending block order. A bitmap covers
// 8,192 IDs per pass. Skip unoccupied ranges without a bank-sized table.
kernel void compact_indices(
    device const uint *ids [[buffer(0)]], device uint *ranks [[buffer(1)]],
    device uint *list [[buffer(2)]], device atomic_uint &invalid [[buffer(3)]],
    constant uint2 &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint bitmap[256], next_id;
    threadgroup uint prefix[256], total;
    const uint count = p.x, blocks = p.y;
    if (tid == 0) total = 0;
    uint base = 0;
    do {
        atomic_store_explicit(&bitmap[tid], 0u, memory_order_relaxed);
        if (tid == 0) atomic_store_explicit(&next_id, blocks, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint next = blocks;
        for (ulong i = tid; i < count; i += 256) {
            const uint id = ids[i];
            if (id >= blocks) {
                atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
            } else if (id >= base) {
                uint slot = id - base;
                if (slot >= 8192)
                    next = min(next, id);
                else
                    atomic_fetch_or_explicit(&bitmap[slot / 32], 1u << (slot % 32), memory_order_relaxed);
            }
        }
        if (next < blocks) atomic_fetch_min_explicit(&next_id, next, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint words = min(256u, 1u + (blocks - base - 1) / 32);
        if (tid == 0) {
            uint offset = total;
            for (uint w = 0; w < words; ++w) {
                prefix[w] = offset;
                offset += popcount(atomic_load_explicit(&bitmap[w], memory_order_relaxed));
            }
            total = offset;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < words) {
            ulong out = ulong(prefix[tid]) + 1;
            uint bits = atomic_load_explicit(&bitmap[tid], memory_order_relaxed);
            while (bits) {
                list[out++] = base + tid * 32 + ctz(bits);
                bits &= bits - 1;
            }
        }
        for (ulong i = tid; i < count; i += 256) {
            const uint id = ids[i];
            if (id < base || id >= blocks || id - base >= 8192) continue;
            const uint slot = id - base, word = slot / 32;
            const uint bits = atomic_load_explicit(&bitmap[word], memory_order_relaxed);
            ranks[i] = prefix[word] + popcount(bits & ((1u << (slot % 32)) - 1));
        }
        base = atomic_load_explicit(&next_id, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } while (base < blocks);
    if (tid == 0) list[0] = total;
}

// Protect all referenced slots before choosing any victims. This single
// workgroup keeps all hit IDs and the inverse map on the device.
kernel void lookup_blocks(
    device const uint *ids [[buffer(0)]], device const uint *keys [[buffer(1)]],
    device atomic_uint *used [[buffer(2)]], device uint *ranks [[buffer(3)]],
    device uint2 *list [[buffer(4)]], device atomic_uint &invalid [[buffer(5)]],
    constant uint4 &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]])
{
    const uint count = p.x, blocks = p.y, capacity = p.z;
    threadgroup atomic_uint first_miss;
    if (tid == 0) atomic_store_explicit(&first_miss, blocks, memory_order_relaxed);
    for (ulong s = tid; s < capacity; s += 256)
        atomic_store_explicit(&used[s], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint first = blocks;
    for (ulong i = tid; i < count; i += 256) {
        const uint id = ids[i];
        if (id >= blocks) {
            atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
            ranks[i] = 0;
            continue;
        }
        uint s = 0;
        while (s < capacity && keys[s] != id) ++s;
        ranks[i] = s;
        if (s < capacity)
            atomic_store_explicit(&used[s], 1u, memory_order_relaxed);
        else
            first = min(first, ids[i]);
    }
    if (first < blocks) atomic_fetch_min_explicit(&first_miss, first, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    threadgroup uint slot, key;
    uint total = 0, misses = 0, hand = p.w;
    if (tid == 0) {
        for (uint s = 0; s < capacity; ++s)
            total += atomic_load_explicit(&used[s], memory_order_relaxed);
    }
    // Choose one destination per distinct miss, in storage order.
    // Resolve all duplicates in parallel and find the next missing ID
    // in the same pass. A warm request needs no second scan of the IDs.
    for (;;) {
        if (tid == 0) {
            uint next = atomic_load_explicit(&first_miss, memory_order_relaxed);
            if (next == blocks) {
                list[0] = uint2(misses, total);
                slot = capacity;
            } else if (total == capacity) {
                list[0] = uint2(0);
                slot = capacity;
            } else {
                while (atomic_load_explicit(&used[hand], memory_order_relaxed))
                    hand = hand + 1 == capacity ? 0 : hand + 1;
                slot = hand;
                atomic_store_explicit(&used[hand], 1u, memory_order_relaxed);
                hand = hand + 1 == capacity ? 0 : hand + 1;
                key = next;
                list[++misses] = uint2(key, slot);
                ++total;
                atomic_store_explicit(&first_miss, blocks, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == capacity) return;
        first = blocks;
        // Each thread exclusively owns these positions across all passes.
        for (ulong i = tid; i < count; i += 256) {
            if (ranks[i] != capacity) continue;
            if (ids[i] == key) ranks[i] = slot;
            else first = min(first, ids[i]);
        }
        if (first < blocks) atomic_fetch_min_explicit(&first_miss, first, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// A single workgroup builds a bounded list of row positions. A position
// occurs once, even when many rows select the same weight.
kernel void window_positions(
    device const uint *ranks [[buffer(0)]], device uint *list [[buffer(1)]],
    constant uint *p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint count;
    if (tid == 0) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong i = tid; i < p[0]; i += 256) {
        uint rank = ranks[i];
        if (rank >= p[1] && rank < p[2]) {
            uint dest = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
            list[1ul + dest] = uint(i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) list[0] = atomic_load_explicit(&count, memory_order_relaxed);
}

// Copy words without interpreting their scalar type. All three outputs
// use the same compact row order, which need not be stable across runs.
kernel void pack_rows(
    device const uint *features [[buffer(0)]], device const uint *ranks [[buffer(1)]],
    device const uint *list [[buffer(2)]], device uint *packed [[buffer(3)]],
    device uint *local_ranks [[buffer(4)]], device uint *positions [[buffer(5)]],
    constant uint2 &p [[buffer(6)]], uint2 at [[thread_position_in_grid]])
{
    uint source = list[1ul + at.y];
    if (at.x == 0) {
        positions[at.y] = source;
        local_ranks[at.y] = ranks[source] - p.y;
    }
    packed[ulong(at.y) * p.x + at.x] = features[ulong(source) * p.x + at.x];
}

kernel void scatter_rows(
    device const uint *positions [[buffer(0)]], device const uint *values [[buffer(1)]],
    device atomic_uint *out [[buffer(2)]], device atomic_uint &invalid [[buffer(3)]],
    constant uint2 &p [[buffer(4)]], uint2 at [[thread_position_in_grid]])
{
    uint dest = positions[at.y];
    if (dest >= p.y) {
        atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        return;
    }
    atomic_store_explicit(&out[ulong(dest) * p.x + at.x],
                          values[ulong(at.y) * p.x + at.x], memory_order_relaxed);
}
