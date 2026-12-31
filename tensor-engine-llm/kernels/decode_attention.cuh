// Single-query GQA. Each block processes a stripe of the visible KV prefix.
// Grid dimensions stay fixed during graph replay. The rotary table carries
// the actual position, which may leave stripes empty after KV growth.
__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Partial record: maximum score, sum of shifted exponentials and the
// unnormalized weighted value vector. Eight warps cooperate on 32 keys.
extern "C" __global__ void attention_split(
    const float *q, const float *table, const float *cache, float *partial,
    unsigned groups, unsigned width, unsigned long long plane, float scale)
{
    const unsigned head = blockIdx.x, part = blockIdx.y;
    const unsigned t = threadIdx.x, lane = t%32, warp = t/32;
    const unsigned stride = groups*width;
    const size_t visible = (size_t)__float_as_uint(table[0]) + 1;
    const size_t start = visible*part/gridDim.y;
    const size_t end = visible*(part+1)/gridDim.y;
    const unsigned column = (head/(gridDim.x/groups))*width;
    float *record = partial + ((size_t)head*gridDim.y+part)*(width+2);
    __shared__ float query[256], weights[32], scores[32], adjust;
    if (t < width/2) {
        const size_t j = (size_t)head*width + 2*t;
        const float a = q[j], b = q[j+1];
        query[2*t] = a * table[1+2*t] - b * table[2+2*t];
        query[2*t+1] = b * table[1+2*t] + a * table[2+2*t];
    }
    __syncthreads();
    const unsigned workers = 256/width;
    float numerator = 0.f, maximum = -INFINITY, sum = 0.f;
    for (size_t base = start; base < end; base += 32) {
        const unsigned count = min((size_t)32, end-base);
        for (unsigned j = warp; j < count; j += 8) {
            float dot = 0.f;
            for (unsigned c = lane; c < width; c += 32)
                dot = fmaf(query[c], kv_row(cache,plane,base+j,stride,false)[column+c], dot);
            dot = warp_sum(dot);
            if (!lane) scores[j] = dot*scale;
        }
        __syncthreads();
        if (warp == 0) {
            const float score = lane < count ? scores[lane] : -INFINITY;
            const float next = fmaxf(maximum,warp_max(score));
            const float factor = expf(maximum-next);
            const float weight = expf(score-next);
            weights[lane] = weight;
            sum = sum*factor + warp_sum(weight);
            maximum = next;
            if (!lane) adjust = factor;
        }
        __syncthreads();
        numerator *= adjust;
        for (unsigned j = t/width; j < count; j += workers)
            numerator = fmaf(weights[j], kv_row(cache,plane,base+j,stride,true)[column+t%width], numerator);
        __syncthreads();
    }
    // Reuse the rotated query storage after the last dot product.
    query[t] = numerator;
    __syncthreads();
    if (t < width) {
        float value = query[t];
        for (unsigned i = 1; i < workers; ++i) value += query[i*width+t];
        record[2+t] = value;
    }
    if (!t) {
        record[0] = maximum;
        record[1] = sum;
    }
}

// Align all partial sums to the global maximum before normalizing once.
extern "C" __global__ void attention_merge(
    const float *partial, float *out, unsigned width, unsigned parts)
{
    const unsigned t = threadIdx.x;
    const float *records = partial + (size_t)blockIdx.x*parts*(width+2);
    __shared__ float factors[32];
    if (t < 32) {
        const float m = t < parts ? records[t*(width+2)] : -INFINITY;
        const float d = t < parts ? records[t*(width+2)+1] : 0.f;
        const float factor = expf(m-warp_max(m));
        factors[t] = factor/warp_sum(d*factor);
    }
    __syncthreads();
    float value = 0.f;
    for (unsigned p = 0; p < parts; ++p)
        value = fmaf(factors[p], records[p*(width+2)+2+t], value);
    out[(size_t)blockIdx.x*width+t] = value;
}
