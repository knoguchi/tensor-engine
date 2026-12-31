// Queries and keys already include positional encoding. Each CTA reads
// only this rank's KV rows. One rank can normalize directly (full cache).
extern "C" __global__ void shard_attention(
    const float *q, const float *keys, const float *values, const unsigned char *mask,
    float *out, unsigned heads, unsigned groups, unsigned width, unsigned tokens,
    float scale, unsigned partial)
{
    const unsigned t = threadIdx.x, lane = t % 32;
    const unsigned row = blockIdx.x / heads;
    const unsigned group = (blockIdx.x % heads) / (heads / groups);
    const size_t stride = groups * width, col = group * width;
    q += (size_t)blockIdx.x * width;
    mask += (size_t)row * tokens;
    __shared__ float scores[32], weights[32], adjust;
    float maximum = -INFINITY, sum = 0.f, numerator = 0.f;
    for (size_t base = 0; base < tokens; base += 32) {
        const unsigned count = min((size_t)32, tokens-base);
        for (unsigned j = t/32; j < count; j += 8) {
            if (!mask[base+j]) {
                if (!lane) scores[j] = -INFINITY;
                continue;
            }
            const float *k = keys + (base+j)*stride + col;
            float dot = 0.f;
            for (unsigned c = lane; c < width; c += 32)
                dot = fmaf(q[c], k[c], dot);
            dot = warp_sum(dot);
            if (!lane) scores[j] = dot*scale;
        }
        __syncthreads();
        if (t < 32) {
            const float score = t < count ? scores[t] : -INFINITY;
            const float next = fmaxf(maximum, warp_max(score));
            // Empty tiles have no mass, including when the prefix is empty.
            const float factor = sum > 0.f ? expf(maximum-next) : 0.f;
            const float w = score == -INFINITY ? 0.f : expf(score-next);
            weights[t] = w;
            sum = fmaf(sum, factor, warp_sum(w));
            maximum = next;
            if (!t) adjust = factor;
        }
        __syncthreads();
        if (t < width) {
            numerator *= adjust;
            for (unsigned j = 0; j < count; ++j)
                if (weights[j] != 0.f)
                    numerator = fmaf(weights[j], values[(base+j)*stride+col+t], numerator);
        }
        __syncthreads();
    }
    if (partial) {
        float *record = out + (size_t)blockIdx.x*(width+2);
        if (!t) {
            record[0] = maximum;
            record[1] = sum;
        }
        if (t < width) record[2+t] = numerator;
    } else {
        __shared__ float denominator;
        if (!t) denominator = sum;
        __syncthreads();
        if (t < width) out[(size_t)blockIdx.x*width+t] =
            denominator > 0.f ? numerator/denominator : 0.f;
    }
}

// Rank-major records allow a single contiguous transfer per remote rank.
extern "C" __global__ void merge_shards(const float *records, float *out,
                                        unsigned width, unsigned parts)
{
    const unsigned t = threadIdx.x;
    const size_t pitch = (size_t)gridDim.x*(width+2);
    records += (size_t)blockIdx.x*(width+2);
    __shared__ float factors[32];
    if (t < 32) {
        const float d = t < parts ? records[t*pitch+1] : 0.f;
        const float m = d > 0.f ? records[t*pitch] : -INFINITY;
        const float maximum = warp_max(m);
        const float factor = d > 0.f ? expf(m-maximum) : 0.f;
        const float total = warp_sum(d*factor);
        factors[t] = total > 0.f ? factor/total : 0.f;
    }
    __syncthreads();
    float value = 0.f;
    for (unsigned p = 0; p < parts; ++p)
        value = fmaf(factors[p], records[p*pitch+2+t], value);
    out[(size_t)blockIdx.x*width+t] = value;
}
