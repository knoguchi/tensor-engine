// Operators of graphs. Compiled without fast math, for NaN and infinity.

/// Writes an integer to an element of the type `to`. `v` has its bits, and is
/// the integer itself unless it is negative.
inline void store_integer(uint to, ulong v, bool negative, device void *out, ulong z)
{
    const long s = long(v);
    switch (to) {
        case 0: ((device float *)out)[z] = negative ? float(s) : float(v); break;
        case 1: ((device uint *)out)[z] = negative ? 0u : uint(min(v, 0xfffffffful)); break;
        case 2: ((device char *)out)[z] = char(negative ? max(s, -128l) : long(min(v, 127ul))); break;
        case 3: ((device uchar *)out)[z] = negative ? 0 : uchar(min(v, 255ul)); break;
        case 5: ((device short *)out)[z] = short(negative ? max(s, -32768l) : long(min(v, 32767ul))); break;
        case 6: ((device int *)out)[z] = int(negative ? max(s, -2147483648l) : long(min(v, 2147483647ul))); break;
        case 7: ((device long *)out)[z] = negative ? s : long(min(v, 0x7ffffffffffffffful)); break;
        case 8: ((device ushort *)out)[z] = negative ? 0 : ushort(min(v, 65535ul)); break;
        default: ((device ulong *)out)[z] = negative ? 0 : v; break;
    }
}

/// Like `convert`, if one of the types has a number from 5 on.
inline void convert_integer(uint from, uint to, device const void *a, ulong x, device void *out, ulong z)
{
    if (from == 0) {
        const float v = ((device const float *)a)[x];
        const bool negative = v <= -1.0f;
        // Both comparisons are false for NaN.
        const ulong bits = negative
            ? (v <= -0x1p63f ? 1ul << 63 : ulong(long(v)))
            : (v >= 0x1p64f ? ~0ul : v > 0.0f ? ulong(v) : 0ul);
        store_integer(to, bits, negative, out, z);
        return;
    }
    long v = 0;
    switch (from) {
        case 1: v = ((device const uint *)a)[x]; break;
        case 2: v = ((device const char *)a)[x]; break;
        case 3: v = ((device const uchar *)a)[x]; break;
        case 5: v = ((device const short *)a)[x]; break;
        case 6: v = ((device const int *)a)[x]; break;
        case 7: v = ((device const long *)a)[x]; break;
        case 8: v = ((device const ushort *)a)[x]; break;
        default: v = long(((device const ulong *)a)[x]); break;
    }
    store_integer(to, ulong(v), v < 0 && from != 9, out, z);
}

/// `Float32`, `UInt32`, `Int8` and `UInt8` have the numbers 0 to 3, and `Int16`,
/// `Int32`, `Int64`, `UInt16` and `UInt64` the numbers 5 to 9. The hexadecimal
/// digits of `op` are the types of `a` and `out`. Integers saturate, and NaN
/// becomes 0.
inline void convert(uint op, device const void *a, ulong x, device void *out, ulong z)
{
    const uint from = op >> 4 & 15, to = op & 15;
    if (from > 3 || to > 3) {
        convert_integer(from, to, a, x, out, z);
        return;
    }
    if (from == 0) {
        const float v = ((device const float *)a)[x];
        // The conversion is undefined for numbers that the type does not have.
        switch (to) {
            case 0: ((device float *)out)[z] = v; break;
            case 1: ((device uint *)out)[z] = v >= 4294967296.0f ? 0xffffffffu : v > 0.0f ? uint(v) : 0u; break;
            case 2: ((device char *)out)[z] = v >= 127.0f ? 127 : v <= -128.0f ? -128 : isnan(v) ? 0 : char(int(v)); break;
            default: ((device uchar *)out)[z] = v >= 255.0f ? 255 : v > 0.0f ? uchar(uint(v)) : 0; break;
        }
        return;
    }
    const long v = from == 1 ? long(((device const uint *)a)[x])
        : from == 2 ? long(((device const char *)a)[x])
        : long(((device const uchar *)a)[x]);
    switch (to) {
        case 0: ((device float *)out)[z] = from == 1 ? float(uint(v)) : float(int(v)); break;
        case 1: ((device uint *)out)[z] = v < 0 ? 0u : uint(v); break;
        case 2: ((device char *)out)[z] = v > 127 ? 127 : char(v); break;
        default: ((device uchar *)out)[z] = v < 0 ? 0 : v > 255 ? 255 : uchar(v); break;
    }
}

// Codes 0 to 4 match elementwise_f32. 5 copies 32 bits of any type, and 14,
// 15 and 16 copy 8, 16 and 64 bits. Codes from 256 convert.
kernel void strided_map(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Strided &s [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const ulong3 at = locate(s, i);
    switch (s.op) {
        case 0: out[at.z] = a[at.x] + b[at.y]; break;
        case 1: out[at.z] = a[at.x] * b[at.y]; break;
        case 2: out[at.z] = exp(a[at.x]); break;
        case 3: out[at.z] = sqrt(a[at.x]); break;
        case 4: out[at.z] = 1.0f / a[at.x]; break;
        case 5: ((device uint *)out)[at.z] = ((device const uint *)a)[at.x]; break;
        case 7: out[at.z] = fmax(a[at.x], b[at.y]); break;
        case 8: out[at.z] = fmin(a[at.x], b[at.y]); break;
        case 9: out[at.z] = a[at.x] < b[at.y] ? 1.0f : 0.0f; break;
        case 10: out[at.z] = a[at.x] == b[at.y] ? 1.0f : 0.0f; break;
        case 11: out[at.z] = b[at.y] == 0.0f ? -0.0f : a[at.x]; break;
        case 12: out[at.z] = fabs(a[at.x]); break;
        case 14: ((device uchar *)out)[at.z] = ((device const uchar *)a)[at.x]; break;
        case 15: ((device ushort *)out)[at.z] = ((device const ushort *)a)[at.x]; break;
        case 16: ((device ulong *)out)[at.z] = ((device const ulong *)a)[at.x]; break;
        default:
            if (s.op >= 256) convert(s.op, a, at.x, out, at.z);
            break;
    }
}

// One thread owns each destination. Matching updates are applied in source
// order, even on collisions. Invalid indices never match a destination.
struct ScatterParams {
    uint count, len, inner, selected, x_step, index_step, update_step, add, row_size;
};

kernel void scatter_f32(
    device const float *x [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device const float *updates [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant ScatterParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.count) return;
    const ulong row = i / p.row_size;
    const uint offset = i % p.row_size;
    const uint position = offset / p.inner;
    const uint dest = position % p.len;
    const ulong outer = position / p.len;
    const ulong first = row * p.update_step + outer * p.selected * p.inner + offset % p.inner;
    float value = x[row * p.x_step + offset];
    for (uint j = 0; j < p.selected; ++j) {
        if (indices[row * p.index_step + j] == dest) {
            const float v = updates[first + (ulong)j * p.inner];
            value = p.add ? value + v : v;
        }
    }
    out[i] = value;
}

struct Gather {
    uint outer, len, inner, selected, x_step, index_step;
};

// A single flat vector needs only its index map. No division by
// dynamic strides or extraction of the batch and axis coordinates.
kernel void gather_flat_32(
    device const uint *x [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device uint *out [[buffer(2)]],
    device atomic_uint &invalid [[buffer(3)]],
    constant Gather &p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    const uint index = indices[i];
    if (index >= p.len) {
        atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        return;
    }
    out[i] = x[index];
}

template <typename T>
kernel void gather(
    device const T *x [[buffer(0)]],
    device const uint *indices [[buffer(1)]],
    device T *out [[buffer(2)]],
    device atomic_uint &invalid [[buffer(3)]],
    constant Gather &p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    const uint position = i / p.inner, group = position / p.selected;
    const uint row = group / p.outer;
    const uint index = indices[ulong(row) * p.index_step + position % p.selected];
    if (index >= p.len) {
        atomic_store_explicit(&invalid, 1u, memory_order_relaxed);
        return;
    }
    out[i] = x[ulong(row) * p.x_step + (ulong(group % p.outer) * p.len + index) * p.inner + i % p.inner];
}

template [[host_name("gather_32")]] kernel void gather<uint>(
    device const uint *, device const uint *, device uint *, device atomic_uint &, constant Gather &, uint);
template [[host_name("gather_64")]] kernel void gather<ulong>(
    device const ulong *, device const uint *, device ulong *, device atomic_uint &, constant Gather &, uint);
template [[host_name("gather_16")]] kernel void gather<ushort>(
    device const ushort *, device const uint *, device ushort *, device atomic_uint &, constant Gather &, uint);
template [[host_name("gather_8")]] kernel void gather<uchar>(
    device const uchar *, device const uint *, device uchar *, device atomic_uint &, constant Gather &, uint);

/// Arguments of the kernels below. `count` is the number of lines or results.
/// Several threadgroups compute one if `parts` is not 1.
struct Lines {
    uint count, len, inner, parts, k, indices;
};

/// Part `part` of `0..len`.
inline uint2 part_of(uint len, uint parts, uint part)
{
    return uint2(ulong(len) * part / parts, ulong(len) * (part + 1) / parts);
}

#define THREAD \
    uint group [[threadgroup_position_in_grid]], \
    uint thread_index [[thread_index_in_threadgroup]], \
    uint threads [[threads_per_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], \
    uint simds [[simdgroups_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint lanes [[threads_per_simdgroup]]

/// The most SIMD groups in a threadgroup of 256 threads.
#define SIMDS 64

/// The sum of `value` in all threads of the threadgroup.
inline float group_sum(float value, threadgroup float *shared, uint simd, uint simds, uint lane)
{
    value = simd_sum(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = 0.0f;
    for (uint i = 0; i < simds; i++) value += shared[i];
    return value;
}

inline float group_max(float value, threadgroup float *shared, uint simd, uint simds, uint lane)
{
    value = simd_max(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) shared[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = -INFINITY;
    for (uint i = 0; i < simds; i++) value = fmax(value, shared[i]);
    return value;
}

// View reductions only change the input base of each logical line.
// The dense reduction tree and the stride within a line remain unchanged.
struct Reduction {
    Lines lines;
    Strided view;
};

inline ulong line_start(constant Reduction &r, uint i)
{
    if (r.view.count) return locate(r.view, i).x;
    constant Lines &p = r.lines;
    return ulong(i / p.inner) * p.len * p.inner + i % p.inner;
}

kernel void sum_threads(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Reduction &r [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    constant Lines &p = r.lines;
    x += line_start(r, i);
    float3 sum(0,0,1);
    for (uint j = 0; j < p.len; j++) sum = sum_pair(sum,float3(x[ulong(j)*p.inner],0,1));
    out[i] = sum.x*sum.z;
}

kernel void sum_simds(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Reduction &r [[buffer(2)]],
    THREAD)
{
    constant Lines &p = r.lines;
    const uint i = group * simds + simd;
    if (i >= p.count) return;
    x += p.parts > 1 ? ulong(i)*p.len*4 : line_start(r, i);
    float3 sum(0,0,1);
    for (uint j = lane; j < p.len; j += lanes) {
        float3 next = p.parts > 1 ? ((device const float3 *)x)[j]
                                  : float3(x[ulong(j)*p.inner],0,1);
        sum = sum_pair(sum,next);
    }
    sum = sum_lanes(sum,lanes);
    if (lane == 0) out[i] = sum.x*sum.z;
}

kernel void sum_groups(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Reduction &r [[buffer(2)]],
    THREAD)
{
    constant Lines &p = r.lines;
    threadgroup float3 shared[SIMDS];
    const uint i = group / p.parts;
    const uint2 range = part_of(p.len, p.parts, group % p.parts);
    x += line_start(r, i);
    float3 sum(0,0,1);
    for (uint j = range.x + thread_index; j < range.y; j += threads)
        sum = sum_pair(sum,float3(x[ulong(j)*p.inner],0,1));
    sum = sum_lanes(sum,lanes);
    if (lane==0) shared[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index==0) {
        sum=shared[0];
        for(uint j=1;j<simds;j++) sum=sum_pair(sum,shared[j]);
        if(p.parts>1) ((device float3 *)out)[group]=sum;
        else out[group] = sum.x*sum.z;
    }
}

/// The codes of `Call::Reduce` and `Call::Cumulative`, which are in `k`.
inline float combine(uint op, float a, float b)
{
    return op == 0 ? fmax(a, b) : op == 1 ? fmin(a, b) : op == 2 ? a * b : a + b;
}

/// Changes nothing in `combine`: of NaN and a number, the number is the result.
inline float neutral(uint op)
{
    return op == 2 ? 1.0f : op == 3 ? 0.0f : NAN;
}

/// Combines along one axis, in one thread for each result.
kernel void reduce_threads(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Reduction &r [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    constant Lines &p = r.lines;
    x += line_start(r, i);
    float value = neutral(p.k);
    for (uint j = 0; j < p.len; j++) value = combine(p.k, value, x[ulong(j) * p.inner]);
    out[i] = value;
}

/// With a threadgroup of 256 threads for each result.
kernel void reduce_groups(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Reduction &r [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    constant Lines &p = r.lines;
    threadgroup float shared[256];
    x += line_start(r, group);
    float value = neutral(p.k);
    for (uint j = t; j < p.len; j += 256) value = combine(p.k, value, x[ulong(j) * p.inner]);
    shared[t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_size = 128; half_size > 0; half_size /= 2) {
        if (t < half_size) shared[t] = combine(p.k, shared[t], shared[t + half_size]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) out[group] = shared[0];
}

/// With a threadgroup of 256 threads for each line, each of which has a part.
kernel void cumulative_groups(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup float shared[2][256];
    x += ulong(group) * p.len;
    out += ulong(group) * p.len;
    const uint2 range = part_of(p.len, 256, t);
    float value = neutral(p.k);
    for (uint i = range.x; i < range.y; i++) value = combine(p.k, value, x[i]);
    shared[0][t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each step doubles the parts that a value covers.
    uint now = 0;
    for (uint step = 1; step < 256; step *= 2) {
        shared[1 - now][t] = t < step ? shared[now][t] : combine(p.k, shared[now][t - step], shared[now][t]);
        now = 1 - now;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    value = t == 0 ? neutral(p.k) : shared[now][t - 1];
    for (uint i = range.x; i < range.y; i++) {
        value = combine(p.k, value, x[i]);
        out[i] = value;
    }
}

/// With a SIMD group for each line.
kernel void softmax_simds(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    THREAD)
{
    const uint line = group * simds + simd;
    if (line >= p.count) return;
    x += ulong(line) * p.len;
    out += ulong(line) * p.len;
    float largest = -INFINITY, sum = 0.0f;
    for (uint i = lane; i < p.len; i += lanes) largest = fmax(largest, x[i]);
    largest = simd_max(largest);
    for (uint i = lane; i < p.len; i += lanes) sum += exp(x[i] - largest);
    sum = simd_sum(sum);
    for (uint i = lane; i < p.len; i += lanes) out[i] = exp(x[i] - largest) / sum;
}

/// With a threadgroup for each line.
kernel void softmax_groups(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    THREAD)
{
    threadgroup float shared[SIMDS];
    x += ulong(group) * p.len;
    out += ulong(group) * p.len;
    float largest = -INFINITY, sum = 0.0f;
    for (uint i = thread_index; i < p.len; i += threads) largest = fmax(largest, x[i]);
    largest = group_max(largest, shared, simd, simds, lane);
    for (uint i = thread_index; i < p.len; i += threads) sum += exp(x[i] - largest);
    sum = group_sum(sum, shared, simd, simds, lane);
    for (uint i = thread_index; i < p.len; i += threads) out[i] = exp(x[i] - largest) / sum;
}

/// The first step with `parts` threadgroups for each line. Each writes its
/// largest element, and the sum of the exponentials relative to it.
kernel void softmax_parts(
    device const float *x [[buffer(0)]],
    device float2 *partial [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    THREAD)
{
    threadgroup float shared[SIMDS];
    x += ulong(group / p.parts) * p.len;
    const uint2 range = part_of(p.len, p.parts, group % p.parts);
    float largest = -INFINITY, sum = 0.0f;
    for (uint i = range.x + thread_index; i < range.y; i += threads) largest = fmax(largest, x[i]);
    largest = group_max(largest, shared, simd, simds, lane);
    // Another part may have a finite element.
    const float base = largest == -INFINITY ? 0.0f : largest;
    for (uint i = range.x + thread_index; i < range.y; i += threads) sum += exp(x[i] - base);
    sum = group_sum(sum, shared, simd, simds, lane);
    if (thread_index == 0) partial[group] = float2(largest, sum);
}

/// The second step, with the same threadgroups.
kernel void softmax_join(
    device const float *x [[buffer(0)]],
    device const float2 *partial [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Lines &p [[buffer(3)]],
    THREAD)
{
    const uint line = group / p.parts;
    x += ulong(line) * p.len;
    out += ulong(line) * p.len;
    partial += ulong(line) * p.parts;
    const uint2 range = part_of(p.len, p.parts, group % p.parts);
    float largest = -INFINITY, sum = 0.0f;
    for (uint i = lane; i < p.parts; i += lanes) largest = fmax(largest, partial[i].x);
    largest = simd_max(largest);
    for (uint i = lane; i < p.parts; i += lanes) sum += exp(partial[i].x - largest) * partial[i].y;
    sum = simd_sum(sum);
    for (uint i = range.x + thread_index; i < range.y; i += threads) out[i] = exp(x[i] - largest) / sum;
}

/// Element `i` as a number that is larger for the elements that `top_k` puts
/// first: the larger ones, then those at a lower position. NaN comes last.
/// Never 0.
inline ulong top_key(float x, uint i)
{
    const uint bits = as_type<uint>(x), size = bits & 0x7fffffffu;
    const uint order = size > 0x7f800000u ? 0
        : size == 0 ? 0x80000000u // -0 equals 0
        : bits >> 31 ? ~bits : bits | 0x80000000u;
    return ulong(order) << 32 | ulong(~i);
}

inline uint top_result(device const float *x, ulong key, uint want_indices)
{
    const uint i = ~uint(key);
    return want_indices ? i : as_type<uint>(x[i]);
}

/// The largest key of the SIMD group.
inline ulong simd_top(ulong key)
{
    const uint high = simd_max(uint(key >> 32));
    return ulong(high) << 32 | simd_max(uint(key >> 32) == high ? uint(key) : 0u);
}

/// For short lines. A thread for each element counts those that come before it.
kernel void top_ranks(
    device const float *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint t [[thread_position_in_grid]])
{
    const uint line = t / p.len, i = t % p.len;
    x += ulong(line) * p.len;
    const ulong key = top_key(x[i], i);
    uint rank = 0;
    for (uint j = 0; j < p.len && rank < p.k; j++) rank += top_key(x[j], j) > key;
    if (rank < p.k) out[ulong(line) * p.k + rank] = top_result(x, key, p.indices);
}

/// For k = 1, with a SIMD group for each line.
kernel void top_1(
    device const float *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    THREAD)
{
    const uint line = group * simds + simd;
    if (line >= p.count) return;
    x += ulong(line) * p.len;
    ulong best = 0;
    for (uint i = lane; i < p.len; i += lanes) best = max(best, top_key(x[i], i));
    best = simd_top(best);
    if (lane == 0) out[line] = top_result(x, best, p.indices);
}

/// The most results of a line, `MAX_K` of tensor_engine_runtime::strided.
#define MAX_K 64

/// With one thread for each line, which keeps the first keys in order.
kernel void top_threads(
    device const float *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint line [[thread_position_in_grid]])
{
    ulong keys[MAX_K] = {};
    x += ulong(line) * p.len;
    const uint last = p.k - 1;
    for (uint i = 0; i < p.len; i++) {
        const ulong key = top_key(x[i], i);
        if (key < keys[last]) continue;
        uint at = last;
        for (; at > 0 && keys[at - 1] < key; at--) keys[at] = keys[at - 1];
        keys[at] = key;
    }
    for (uint i = 0; i < p.k; i++) out[ulong(line) * p.k + i] = top_result(x, keys[i], p.indices);
}

constant uint CANDIDATES = 512;

/// Sorts `count` keys, a power of two up to twice the 256 threads, largest
/// first.
inline void sort_keys(threadgroup ulong *keys, uint count, uint t)
{
    for (uint size = 2; size <= count; size *= 2) {
        for (uint step = size / 2; step > 0; step /= 2) {
            if (t < count / 2) {
                const uint i = t / step * 2 * step + t % step;
                const ulong a = keys[i], b = keys[i + step];
                if ((a < b) == ((i / size) % 2 == 0)) {
                    keys[i] = b;
                    keys[i + step] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// Leaves the first `k` of the keys `from..to`, in order, in `keys`. Needs 256
/// threads.
template <typename Key>
inline void select_top(
    threadgroup ulong *keys, threadgroup atomic_uint &found, uint2 range, uint k, uint t, Key key)
{
    // At least k keys are not below the k-th of the largest keys of each
    // thread, and usually few more.
    ulong best = 0;
    for (uint i = range.x + t; i < range.y; i += 256) best = max(best, key(i));
    keys[t] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // For both the partial and final argmax, reduce packed keys with
    // the same comparison used for general TopK, including tied values.
    if (k == 1) {
        for (uint stride = 128; stride; stride >>= 1) {
            if (t < stride) keys[t] = max(keys[t], keys[t + stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    sort_keys(keys, 256, t);
    for (;;) {
        const ulong least = keys[k - 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        keys[t] = keys[t + 256] = 0;
        if (t == 0) atomic_store_explicit(&found, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = range.x + t; i < range.y; i += 256) {
            const ulong candidate = key(i);
            if (candidate < least) continue;
            const uint slot = atomic_fetch_add_explicit(&found, 1, memory_order_relaxed);
            if (slot < CANDIDATES) keys[slot] = candidate;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = atomic_load_explicit(&found, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sort_keys(keys, count <= 256 ? 256 : CANDIDATES, t);
        // If some did not fit, the k-th of those that did is a higher limit.
        if (count <= CANDIDATES) return;
    }
}

struct ElementKeys {
    device const float *x;
    ulong operator()(uint i) const { return top_key(x[i], i); }
};

struct StoredKeys {
    device const ulong *keys;
    ulong operator()(uint i) const { return keys[i]; }
};

/// One threadgroup of 256 threads for each line.
kernel void top_groups(
    device const float *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup ulong keys[CANDIDATES];
    threadgroup atomic_uint found;
    x += ulong(group) * p.len;
    select_top(keys, found, uint2(0, p.len), p.k, t, ElementKeys{x});
    if (t < p.k) out[ulong(group) * p.k + t] = top_result(x, keys[t], p.indices);
}

/// With `parts` threadgroups for each line. Each writes the first `k` keys of
/// its part.
kernel void top_parts(
    device const float *x [[buffer(0)]],
    device ulong *partial [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup ulong keys[CANDIDATES];
    threadgroup atomic_uint found;
    x += ulong(group / p.parts) * p.len;
    select_top(keys, found, part_of(p.len, p.parts, group % p.parts), p.k, t, ElementKeys{x});
    if (t < p.k) partial[ulong(group) * p.k + t] = keys[t];
}

/// Merges the parts of each line.
kernel void top_join(
    device const float *x [[buffer(0)]],
    device const ulong *partial [[buffer(1)]],
    device uint *out [[buffer(2)]],
    constant Lines &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup ulong keys[CANDIDATES];
    threadgroup atomic_uint found;
    x += ulong(group) * p.len;
    partial += ulong(group) * p.parts * p.k;
    select_top(keys, found, uint2(0, p.parts * p.k), p.k, t, StoredKeys{partial});
    if (t < p.k) out[ulong(group) * p.k + t] = top_result(x, keys[t], p.indices);
}

/// `MAX_SORTED` of tensor_engine_runtime::strided.
constant uint MAX_SORTED = 2048;

/// Sorts each line in a threadgroup of 256 threads, and writes the first `k`
/// results.
kernel void sort_groups(
    device const float *x [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant Lines &p [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup ulong keys[MAX_SORTED];
    x += ulong(group) * p.len;
    out += ulong(group) * p.k;
    uint count = 512;
    while (count < p.len) count *= 2;
    for (uint i = t; i < count; i += 256) keys[i] = i < p.len ? top_key(x[i], i) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2; size <= count; size *= 2) {
        for (uint step = size / 2; step > 0; step /= 2) {
            for (uint pair = t; pair < count / 2; pair += 256) {
                const uint i = pair / step * 2 * step + pair % step;
                const ulong a = keys[i], b = keys[i + step];
                if ((a < b) == ((i / size) % 2 == 0)) {
                    keys[i] = b;
                    keys[i + step] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = t; i < p.k; i += 256) out[i] = top_result(x, keys[i], p.indices);
}

kernel void set_contains(
    device const uint *set [[buffer(0)]],
    device const uint *input [[buffer(1)]],
    device uint *out [[buffer(2)]],
    constant uint *p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const uint row = i / p[1];
    const uint value = input[row * p[3] + i % p[1]];
    set += row * p[2];
    for (uint j = 0; j < p[0]; ++j) {
        if (set[j] == value) { out[i] = 1; return; }
    }
    out[i] = 0;
}

inline bool earlier(device const float *x, uint i, uint j)
{
    if (i == ~0u) return false;
    if (j == ~0u) return true;
    return top_key(x[i], i) > top_key(x[j], j);
}

kernel void large_top_k(
    device const float *input [[buffer(0)]],
    device const uint *src [[buffer(1)]],
    device uint *dst [[buffer(2)]],
    constant uint *p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup uint tile[256];
    const uint len = p[0], k = p[1], indices = p[2], stride = p[3];
    const uint width = p[4], runs = p[5], groups = p[6], cap = p[7];
    device const float *x = input + group / groups / runs * len;
    const uint run = group / groups, line = run / runs, pair = run % runs;
    const uint offset = pair * width * 2, remaining = len - offset;
    const uint rank = group % groups * 256 + t;
    const uint start = line * stride;
    uint winner;
    if (width == 128) {
        // Bitonic sort of one tile, padding the tail with invalid indices.
        tile[t] = t < remaining ? offset + t : ~0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint size = 2; size <= 256; size *= 2) {
            for (uint step = size / 2; step; step /= 2) {
                if (t < 128) {
                    const uint i = 2 * t - t % step;
                    const uint a = tile[i], b = tile[i + step];
                    if (earlier(x, b, a) == ((i & size) == 0)) {
                        tile[i] = b;
                        tile[i + step] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        winner = tile[t];
    } else {
        if (rank >= min(cap, remaining)) return;
        const uint pitch = min(width, k), base = start + pair * 2 * pitch;
        const uint na = min(pitch, remaining);
        const uint nb = remaining > width ? min(pitch, remaining - width) : 0;
        // Partition the first rank elements between the two sorted runs.
        // Every lane finds its own partition, including an unpaired tail.
        uint lo = rank > nb ? rank - nb : 0, hi = min(rank, na);
        while (lo < hi) {
            const uint i = lo + (hi - lo) / 2, j = rank - i;
            if (earlier(x, src[base + i], src[base + pitch + j - 1])) lo = i + 1;
            else hi = i;
        }
        const uint j = rank - lo;
        const uint a = lo < na ? src[base + lo] : ~0u;
        const uint b = j < nb ? src[base + pitch + j] : ~0u;
        winner = earlier(x, a, b) ? a : b;
    }
    if (rank >= min(cap, remaining)) return;
    if (runs > 1) dst[start + pair * cap + rank] = winner;
    else dst[line * k + rank] = indices ? winner : as_type<uint>(x[winner]);
}

// Move a 32x32 tile between the unit-stride axes. The other axes (including
// logical rows) select the plane. Padding separates adjacent columns in
// threadgroup memory. Integer lanes preserve signed zeros and NaN payloads.
template <typename T>
kernel void transpose_tile(
    device const T *src [[buffer(0)]],
    device T *dst [[buffer(1)]],
    constant Strided &s [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    threadgroup T tile[32][33];
    const uint x = s.axes - 2, y = s.axes - 1;
    const uint w = s.dims[x], h = s.dims[y];
    const uint nx = (w + 31) / 32, ny = (h + 31) / 32;
    const uint x0 = (group % nx) * 32, y0 = (group / nx % ny) * 32;
    uint plane = group / (nx * ny);
    ulong a = s.a_start, z = s.out_start;
    for (uint d = 0; d < x; ++d) {
        const uint pos = plane % s.dims[d];
        plane /= s.dims[d];
        a += ulong(pos) * s.a[d];
        z += ulong(pos) * s.out[d];
    }
    const uint lane = t % 32;
    for (uint r = t / 32; r < 32; r += 8) {
        if (x0 + lane < w && y0 + r < h)
            tile[r][lane] = src[a + ulong(y0 + r) * s.a[y] + x0 + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t / 32; r < 32; r += 8) {
        if (x0 + r < w && y0 + lane < h)
            dst[z + ulong(x0 + r) * s.out[x] + y0 + lane] = tile[lane][r];
    }
}

template [[host_name("transpose_8")]] kernel void transpose_tile<uchar>(
    device const uchar *, device uchar *, constant Strided &, uint, uint);
template [[host_name("transpose_16")]] kernel void transpose_tile<ushort>(
    device const ushort *, device ushort *, constant Strided &, uint, uint);
template [[host_name("transpose_32")]] kernel void transpose_tile<uint>(
    device const uint *, device uint *, constant Strided &, uint, uint);
template [[host_name("transpose_64")]] kernel void transpose_tile<ulong>(
    device const ulong *, device ulong *, constant Strided &, uint, uint);

struct RMS {
    uint width, lines, weights, per_row_x, per_row_w;
    float scale, epsilon;
};

// Each group owns a complete line. Only partial sums cross SIMD groups.
kernel void rms_norm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RMS &p [[buffer(3)]],
    THREAD)
{
    const uint row = group / p.lines, line = group % p.lines;
    x += ulong(row * p.per_row_x * p.lines + line) * p.width;
    w += ulong(row * p.per_row_w * p.weights + line % p.weights) * p.width;
    out += ulong(group) * p.width;
    threadgroup float3 shared[SIMDS];
    float3 sum(0,0,1);
    for (uint j = thread_index; j < p.width; j += threads) {
        const float v = x[j];
        sum = sum_pair(sum, float3(v*v,0,1));
    }
    sum = sum_lanes(sum,lanes);
    if (lane == 0) shared[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        sum = shared[0];
        for (uint j = 1; j < simds; j++) sum = sum_pair(sum,shared[j]);
        shared[0].x = 1.0f / sqrt((sum.x * sum.z) * p.scale + p.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = thread_index; j < p.width; j += threads)
        out[j] = (x[j] * shared[0].x) * w[j];
}
