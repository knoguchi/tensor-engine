// Float32 tensors stored as binary16 (2) or bfloat16 (3).
// Decode into integer bits so even BF16 subnormals survive storage conversion.
inline uint expanded_bits(ushort raw, uint encoding) {
    const uint bits = raw;
    if (encoding == 3) return bits << 16;
    const uint sign = (bits & 0x8000u) << 16;
    const uint exponent = (bits >> 10) & 31u;
    const uint fraction = bits & 1023u;
    if (exponent == 0) {
        if (fraction == 0) return sign;
        const uint shift = clz(fraction) - 21u;
        return sign | ((113u - shift) << 23) | ((fraction << (shift + 13)) & 0x7fffffu);
    }
    return sign | ((exponent == 31 ? 255u : exponent + 112u) << 23) | (fraction << 13);
}

kernel void decode_half_storage(device const ushort *src [[buffer(0)]],
                                device uint *dst [[buffer(1)]],
                                constant uint *p [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    dst[i] = expanded_bits(src[i % p[0]], p[1]);
}

struct HalfProduct {
    Strided batch;
    uint rows, k, m, lhs, rhs, period;
};

inline float read_storage(device const ushort *x, ulong i, uint encoding) {
    if (encoding == 0) return ((device const float *)x)[i];
    if (encoding == 2) return float(as_type<half>(x[i]));
    return as_type<float>(uint(x[i]) << 16);
}

// Without a full output tile, split each dot product over the SIMD group.
kernel void half_product_vectors(device const ushort *a [[buffer(0)]],
                                 device const ushort *b [[buffer(1)]],
                                 device float *out [[buffer(2)]],
                                 constant HalfProduct &p [[buffer(3)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const ulong i = ulong(group)*8 + simd;
    const ulong batch = i / p.m / p.rows;
    if (batch >= p.batch.count) return;
    const ulong3 start = locate(p.batch, uint(batch));
    const ulong y = i / p.m % p.rows;
    const ulong row = p.period ? y % p.period : y;
    float acc = 0.0f;
    for (ulong k = lane; k < p.k; k += 32) {
        const float x = read_storage(a, start.x + row * p.k + k, p.lhs);
        const float w = read_storage(b, start.y + k * p.m + i % p.m, p.rhs);
        acc = fma(x, w, acc);
    }
    const float value = simd_sum(acc);
    if (lane == 0) out[i] = value;
}

// Fallback for other subgroup widths.
kernel void half_product_elements(device const ushort *a [[buffer(0)]],
                                  device const ushort *b [[buffer(1)]],
                                  device float *out [[buffer(2)]],
                                  constant HalfProduct &p [[buffer(3)]],
                                  uint3 at [[thread_position_in_grid]]) {
    const ulong3 start = locate(p.batch, at.z);
    const ulong row = p.period ? at.y % p.period : at.y;
    float acc = 0.0f;
    for (ulong k = 0; k < p.k; ++k) {
        const float x = read_storage(a, start.x + row * p.k + k, p.lhs);
        const float y = read_storage(b, start.y + k * p.m + at.x, p.rhs);
        acc = fma(x, y, acc);
    }
    out[(ulong(at.z) * p.rows + at.y) * p.m + at.x] = acc;
}

#ifdef HALF_SIMD
// Each Apple SIMD lane owns two adjacent values of an 8x8 fragment.
// A complete tile reuses each input fragment in four products, without
// bounds checks or row replication in the inner loop.
template<uint N, bool full>
kernel void half_product(device const ushort *a [[buffer(0)]],
                         device const ushort *b [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant HalfProduct &p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint tile = group * 8 + simd, width = 8*N;
    const uint across = (p.m + width-1) / width, down = (p.rows + width-1) / width;
    const uint batch = tile / across / down;
    if (batch >= p.batch.count) return;
    const uint first = tile / across % down * width, col = tile % across * width;
    const ulong3 start = locate(p.batch, batch);
    const uint r = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint c = ((lane & 1) << 1) | ((lane & 8) >> 1);
    simdgroup_float8x8 acc[N][N];
    for (uint i = 0; i < N; ++i)
        for (uint j = 0; j < N; ++j)
            acc[i][j] = simdgroup_float8x8(0.0f);
    for (ulong k = 0; k < p.k; k += 8) {
        simdgroup_float8x8 left[N], right[N];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            const uint y = first + 8*i + r;
            const ulong row = (!full && p.period) ? y % p.period : y;
            for (uint q = 0; q < 2; ++q) {
                const uint x = col + 8*i + c + q;
                left[i].thread_elements()[q] = full || (y < p.rows && k+c+q < p.k)
                    ? read_storage(a, start.x + row*p.k + k+c+q, p.lhs) : 0.0f;
                right[i].thread_elements()[q] = full || (x < p.m && k+r < p.k)
                    ? read_storage(b, start.y + (k+r)*p.m + x, p.rhs) : 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < N; ++j)
                simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
    }
    out += ulong(batch) * p.rows * p.m;
    for (uint i = 0; i < N; ++i)
        for (uint j = 0; j < N; ++j)
            for (uint q = 0; q < 2; ++q) {
                const uint y = first + i*8 + r, x = col + j*8 + c + q;
                if (full || (y < p.rows && x < p.m)) out[ulong(y)*p.m+x] = acc[i][j].thread_elements()[q];
            }
}
template [[host_name("half_product_tiles")]] kernel void half_product<2,false>(device const ushort *, device const ushort *, device float *, constant HalfProduct &, uint, uint, uint);
template [[host_name("half_product_full")]] kernel void half_product<4,true>(device const ushort *, device const ushort *, device float *, constant HalfProduct &, uint, uint, uint);
#endif
