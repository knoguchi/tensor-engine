// Four consecutive queries of one head share every KV load. A half warp
// reads one 64-wide vector and a full warp normalizes one score row.
// The cache stays in token-major F32 layout, including a previous prefix.
extern "C" __global__ void prefill_attention(
    const float *q, const float *table, const float *cache, float *out,
    unsigned heads, unsigned kv_heads, unsigned tokens,
    unsigned long long plane, float scale)
{
    constexpr unsigned rows = 4, workers = 8, tile = 64;
    const unsigned t = threadIdx.x, lane = t%16, worker = t/16, warp = t/32;
    const unsigned first = blockIdx.x / heads * rows;
    const unsigned head = blockIdx.x % heads;
    const unsigned group = head / (heads / kv_heads);
    const unsigned valid = min(rows, tokens-first);
    const size_t prefix = (size_t)__float_as_uint(table[0]) + first;
    const size_t stride = kv_heads * 16;
    const float4 *keys = reinterpret_cast<const float4 *>(cache) + group*16;
    const float4 *values = keys + plane/4;
    const size_t idx = ((size_t)first*heads + head)*16 + lane;
    float4 query[rows], y[rows] = {};
    #pragma unroll
    for (unsigned i = 0; i < rows; ++i) {
        // Pad the tail with a valid row so all lanes can cooperate.
        const unsigned row = min(i,valid-1);
        const float4 x = reinterpret_cast<const float4 *>(q)[idx+row*heads*16];
        const float *r = table + 1 + (size_t)(first+row)*64 + lane*4;
        query[i] = make_float4(x.x*r[0]-x.y*r[1], x.y*r[0]+x.x*r[1],
                               x.z*r[2]-x.w*r[3], x.w*r[2]+x.z*r[3]);
    }

    __shared__ float scores[rows][tile], adjust[rows], denom[rows];
    float maximum = -INFINITY, sum = 0.f;
    for (size_t base = 0; base < prefix+valid; base += tile) {
        #pragma unroll
        for (unsigned j = worker; j < tile; j += workers) {
            float4 k = {};
            if (base+j < prefix+valid) k = keys[(base+j)*stride + lane];
            #pragma unroll
            for (unsigned i = 0; i < rows; ++i) {
                const float4 a = query[i];
                float dot = fmaf(a.w,k.w,fmaf(a.z,k.z,fmaf(a.y,k.y,a.x*k.x)));
                #pragma unroll
                for (int d = 8; d; d >>= 1)
                    dot += __shfl_down_sync(0xffffffff,dot,d,16);
                if (!lane) scores[i][j] = base+j <= prefix+i ? dot*scale : -INFINITY;
            }
        }
        __syncthreads();

        // Rescale the previous numerator and denominator when a later
        // tile raises the maximum. Empty suffixes contribute zero.
        float *s = scores[warp] + t%32;
        const float a = s[0], b = s[32];
        const float next = fmaxf(maximum,warp_max(fmaxf(a,b)));
        const float correction = expf(maximum-next);
        const float u = expf(a-next), v = expf(b-next);
        s[0] = u;
        s[32] = v;
        sum = sum*correction + warp_sum(u+v);
        maximum = next;
        if (t%32 == 0) { adjust[warp] = correction; denom[warp] = sum; }
        __syncthreads();

        #pragma unroll
        for (unsigned i = 0; i < rows; ++i) {
            y[i].x *= adjust[i]; y[i].y *= adjust[i];
            y[i].z *= adjust[i]; y[i].w *= adjust[i];
        }
        #pragma unroll
        for (unsigned j = worker; j < tile; j += workers) {
            if (base+j >= prefix+valid) break;
            const float4 value = values[(base+j)*stride + lane];
            #pragma unroll
            for (unsigned i = 0; i < rows; ++i) {
                // A masked NaN in a future value must not affect this row.
                if (base+j > prefix+i) continue;
                const float w = scores[i][j];
                y[i].x = fmaf(w,value.x,y[i].x); y[i].y = fmaf(w,value.y,y[i].y);
                y[i].z = fmaf(w,value.z,y[i].z); y[i].w = fmaf(w,value.w,y[i].w);
            }
        }
        __syncthreads();
    }

    __shared__ float4 partial[rows][workers*16];
    #pragma unroll
    for (unsigned i = 0; i < rows; ++i) partial[i][t] = y[i];
    __syncthreads();
    if (worker < valid) {
        float4 z = partial[worker][lane];
        #pragma unroll
        for (unsigned i = 1; i < workers; ++i) {
            const float4 p = partial[worker][i*16+lane];
            z.x += p.x; z.y += p.y; z.z += p.z; z.w += p.w;
        }
        const float inv = 1.f/denom[worker];
        reinterpret_cast<float4 *>(out)[idx+worker*heads*16] =
            make_float4(z.x*inv,z.y*inv,z.z*inv,z.w*inv);
    }
}
