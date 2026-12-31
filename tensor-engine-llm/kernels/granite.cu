// A regular plane is the key-to-value distance in floats. With bit 63
// set, the low bits select the layer within each 16-token physical page.
// Each session's stable device table holds one page address per entry.
template<class T>
__device__ __forceinline__ T *kv_row(T *cache, size_t plane, size_t token,
                                    size_t stride, bool value) {
    constexpr size_t paged = 1ull << 63;
    if (!(plane & paged)) return cache + token*stride + (value ? plane : 0);
    const auto pages = reinterpret_cast<const unsigned long long *>(cache);
    T *page = reinterpret_cast<T *>(pages[token / 16]);
    return page + ((2*(plane ^ paged) + value)*16 + token%16)*stride;
}

#include "activations.cuh"
#include "decode_attention.cuh"
#include "partitioned_attention.cuh"
#include "prefill_attention.cuh"
#include "flash_attention.cuh"

extern "C" __global__ void rms(const float *x, const float *weight, float *out,
                              unsigned width, float epsilon) {
    const unsigned lane = threadIdx.x;
    const size_t offset = (size_t)blockIdx.x * width;
    const float factor = rms_factor(x,width,epsilon);
    for (size_t j = lane; j < width; j += blockDim.x)
        out[offset + j] = x[offset + j] * factor * weight[j];
}

extern "C" __global__ void residual(const float *x, const float *h, float *out,
                                   unsigned n, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + scale * h[i];
}

extern "C" __global__ void rope(const float *x, const float *c, const float *s,
                               float *out, unsigned pairs, unsigned period) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned j = i % period;
    const float a = x[2*i], b = x[2*i+1];
    out[2*i] = a * c[j] - b * s[j];
    out[2*i+1] = b * c[j] + a * s[j];
}

__device__ __forceinline__ unsigned route_rows(const float *index_bits, unsigned pairs,
                                                 unsigned *rows, unsigned *masks) {
    const unsigned lane = threadIdx.x, warp = threadIdx.y, tid = warp*32+lane;
    const unsigned chunk = blockIdx.z * 1024, expert = blockIdx.y;
    // One bit per route, followed by a warp-wide prefix sum of popcounts.
    for (unsigned j = tid; j < 1024; j += 128) {
        const unsigned pair = chunk + j;
        const bool match = pair < pairs && __float_as_uint(index_bits[pair]) == expert;
        const unsigned bits = __ballot_sync(0xffffffff, match);
        if (lane == 0) masks[j / 32] = bits;
    }
    __syncthreads();
    unsigned prefix = __popc(masks[lane]);
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned prev = __shfl_up_sync(0xffffffff, prefix, d);
        if (lane >= d) prefix += prev;
    }
    const unsigned count = __shfl_sync(0xffffffff, prefix, 31);
    if (blockIdx.x % 4 * 32 >= count) return 0;
    for (unsigned j = warp; j < 32; j += 4) {
        const unsigned bits = masks[j];
        const unsigned end = __shfl_sync(0xffffffff, prefix, j);
        if (bits & (1u << lane))
            rows[end - __popc(bits >> lane)] = chunk + 32*j + lane;
    }
    __syncthreads();

    return count;
}

#include "q8.cuh"
#include "q81.cuh"
#include "expert_mmq.cuh"

// Within a 1024-route chunk every block must agree on the row order:
// different blocks own different 32-row tiles of the same expert.
extern "C" __global__ void grouped_expert_gemm(
    const float *x, const float *bank, const float *index_bits, float *out,
    unsigned pairs, unsigned divisor, unsigned k, unsigned n)
{
    const unsigned lane = threadIdx.x, warp = threadIdx.y;
    const unsigned tid = warp * 32 + lane;
    const unsigned expert = blockIdx.y;
    // Neighboring blocks reuse the same weights for four disjoint row tiles.
    const unsigned column_tile = blockIdx.x / 4;
    const unsigned col = column_tile * 64 + lane;
    __shared__ unsigned masks[32], rows[1024];
    __shared__ __align__(16) float a[32][16], b[16][64];

    const unsigned count = route_rows(index_bits,pairs,rows,masks);
    const unsigned tile = blockIdx.x % 4 * 32;
    const float *w = bank + (size_t)expert * k * n;
    for (unsigned first = tile; first < count; first += 128) {
        float sum[8][2] = {};
        const unsigned row = first + tid/4;
        const size_t src = row < count ? (size_t)(rows[row] / divisor) * k : 0;
        for (size_t base = 0; base < k; base += 16) {
            const unsigned c = tid % 4 * 4;
            if (k % 4 == 0) {
                float4 v = {};
                if (row < count && base+c < k)
                    v = *reinterpret_cast<const float4 *>(x + src + base+c);
                *reinterpret_cast<float4 *>(&a[tid/4][c]) = v;
            } else {
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    a[tid/4][c+i] = row < count && base+c+i < k ? x[src+base+c+i] : 0.f;
            }
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned r = tid/16 + i*8;
                const unsigned j = tid%16 * 4;
                const unsigned dst = column_tile * 64 + j;
                if (n % 4 == 0) {
                    float4 v = {};
                    if (base+r < k && dst < n)
                        v = *reinterpret_cast<const float4 *>(w + (base+r)*n + dst);
                    *reinterpret_cast<float4 *>(&b[r][j]) = v;
                } else {
                    #pragma unroll
                    for (unsigned p = 0; p < 4; ++p)
                        b[r][j+p] = base+r < k && dst+p < n ? w[(base+r)*n+dst+p] : 0.f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (unsigned z = 0; z < 16; ++z) {
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const float v = a[warp + i * 4][z];
                    sum[i][0] = fmaf(v, b[z][lane], sum[i][0]);
                    sum[i][1] = fmaf(v, b[z][lane+32], sum[i][1]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = first + warp + i * 4;
            if (r < count) {
                const size_t offset = (size_t)rows[r] * n + col;
                if (col < n) out[offset] = sum[i][0];
                if (col + 32 < n) out[offset + 32] = sum[i][1];
            }
        }
    }
}

// Single-token TopK routes. Keep eight independent warp streams and
// expose a full group of loads before the dependent FMAs.
extern "C" __global__ void selected_expert_gemv(
    const float *x, const float *bank, const float *index_bits, float *out,
    unsigned experts, unsigned divisor, unsigned k, unsigned n)
{
    const unsigned pair = blockIdx.y;
    const unsigned expert = __float_as_uint(index_bits[pair]);
    if (expert >= experts) return;
    const unsigned col = blockIdx.x * 32 + threadIdx.x;
    x += (size_t)(pair / divisor) * k;
    const float *w = bank + (size_t)expert * k * n + col;
    float sum = 0.f;
    for (size_t base = 0; base < k; base += 64) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const size_t i = base + threadIdx.y + 8*j;
            sum = fmaf(x[i], w[i*n], sum);
        }
    }
    __shared__ float partial[8][32];
    partial[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y == 0) {
        #pragma unroll
        for (unsigned j = 1; j < 8; ++j) sum += partial[j][threadIdx.x];
        out[(size_t)pair*n + col] = sum;
    }
}

// One thread owns one output feature. Consecutive lanes read adjacent
// features of the same choice. Preserve the portable graph's F32 order.
extern "C" __global__ void expert_residual(
    const float *residual, const float *down, const float *shares,
    float *out, unsigned count, unsigned width, unsigned choices, float scale)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t first = (size_t)(i / width) * choices;
    const unsigned col = i % width;
    float sum = 0.f;
    for (unsigned j = 0; j < choices; ++j)
        sum += down[(first + j) * width + col] * shares[first + j];
    out[i] = residual[i] + scale * sum;
}

// Only token IDs cross the bus. The tied weight matrix is [feature, vocab].
extern "C" __global__ void embed(const float *weights, const unsigned *tokens,
                                float *out, unsigned count, unsigned width,
                                unsigned vocab, float scale)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned id = tokens[i / width];
    if (id < vocab) out[i] = weights[(size_t)(i % width) * vocab + id] * scale;
}

// A captured launch reads the current position from the second input word.
// Store the position and both tables together for all layers of this step.
extern "C" __global__ void rotary_table(const unsigned *step, float *table,
                                       unsigned start, unsigned pairs,
                                       unsigned half_width, double base)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned old = step ? step[pairs / half_width] : start;
    if (i == 0) table[0] = __uint_as_float(old);
    const double power = (double)(i % half_width) / half_width;
    double s, c;
    sincos((old + i / half_width) * pow(base, -power), &s, &c);
    table[1 + 2*i] = (float)c;
    table[2 + 2*i] = (float)s;
}

// Keys and values are token-major within a layer. Apply RoPE to new
// keys once, before any query in this step can observe the appended rows.
extern "C" __global__ void append_kv(
    const float *k, const float *v, const float *table,
    float *cache, unsigned pairs, unsigned stride, unsigned width,
    unsigned long long plane)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned j = (2*i / stride) * (width/2) + i % (width/2);
    const unsigned old = __float_as_uint(table[0]);
    const size_t token = (size_t)old + 2*i/stride;
    const size_t dst = 2*i%stride;
    float *keys = kv_row(cache,plane,token,stride,false);
    float *values = kv_row(cache,plane,token,stride,true);
    const float a = k[2*i], b = k[2*i+1];
    keys[dst] = a * table[1+2*j] - b * table[2+2*j];
    keys[dst+1] = b * table[1+2*j] + a * table[2+2*j];
    values[dst] = v[2*i];
    values[dst+1] = v[2*i+1];
}

// Eight warps share one query. Each warp computes a score at a time.
// Online softmax merges 256-key tiles, with constant shared memory.
extern "C" __global__ void causal_attention(
    const float *q, const float *table, const float *cache, float *out,
    unsigned heads, unsigned kv_heads, unsigned width,
    unsigned long long plane, float scale)
{
    __shared__ float query[256], scores[256], scratch[256];
    const unsigned t = threadIdx.x, lane = t % 32;
    const unsigned token = blockIdx.x / heads;
    const unsigned head = (blockIdx.x % heads) / (heads / kv_heads);
    const unsigned stride = kv_heads * width;
    const unsigned start = blockIdx.x * width;
    const unsigned old = __float_as_uint(table[0]);
    const unsigned visible = old + token + 1;
    if (t < width/2) {
        const unsigned j = token*(width/2) + t;
        const float a = q[start + 2*t], b = q[start + 2*t + 1];
        query[2*t] = a * table[1+2*j] - b * table[2+2*j];
        query[2*t+1] = b * table[1+2*j] + a * table[2+2*j];
    }
    __syncthreads();

    const unsigned workers = 256 / width;
    float maximum = -INFINITY, denominator = 0.f, numerator = 0.f;
    for (size_t base = 0; base < visible; base += 256) {
        const unsigned count = min((size_t)256, visible - base);
        const unsigned column = head * width;
        for (unsigned j = t / 32; j < count; j += 8) {
            float dot = 0.f;
            for (unsigned i = lane; i < width; i += 32)
                dot = fmaf(query[i], kv_row(cache,plane,base+j,stride,false)[column+i], dot);
            #pragma unroll
            for (unsigned d = 16; d; d >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, d);
            if (lane == 0) scores[j] = dot * scale;
        }
        __syncthreads();
        scratch[t] = t < count ? scores[t] : -INFINITY;
        __syncthreads();
        for (unsigned d = 128; d; d >>= 1) {
            if (t < d) scratch[t] = fmaxf(scratch[t], scratch[t+d]);
            __syncthreads();
        }
        const float next = fmaxf(maximum, scratch[0]);
        const float adjust = expf(maximum - next);
        maximum = next;
        const float weight = t < count ? expf(scores[t] - maximum) : 0.f;
        __syncthreads();
        scratch[t] = scores[t] = weight;
        __syncthreads();
        for (unsigned d = 128; d; d >>= 1) {
            if (t < d) scratch[t] += scratch[t+d];
            __syncthreads();
        }
        denominator = denominator * adjust + scratch[0];
        numerator *= adjust;
        if (t < workers * width) {
            for (unsigned j = t / width; j < count; j += workers)
                numerator = fmaf(scores[j], kv_row(cache,plane,base+j,stride,true)[column+t%width], numerator);
        }
        __syncthreads();
    }
    scratch[t] = numerator;
    __syncthreads();
    if (t < width) {
        float value = scratch[t];
        for (unsigned i = 1; i < workers; ++i) value += scratch[i*width + t];
        out[start+t] = value / denominator;
    }
}

// Gate and up share a token, expert index and reduction order. Keep both
// accumulators in registers and write only the activated hidden vector.
extern "C" __global__ void expert_gate_up(
    const float *x, const float *gate, const float *up, const float *index_bits,
    float *out, unsigned experts, unsigned k, unsigned n)
{
    const unsigned pair = blockIdx.y;
    const unsigned expert = __float_as_uint(index_bits[pair]);
    if (expert >= experts) return;
    const unsigned lane = threadIdx.x, warp = threadIdx.y;
    const unsigned col = blockIdx.x * 32 + lane;
    const size_t start = (size_t)expert * k * n + col;
    float g = 0.f, u = 0.f;
    for (size_t base = 0; base < k; base += 32) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const size_t i = base + warp + 8*j;
            g = fmaf(x[i], gate[start + i*n], g);
            u = fmaf(x[i], up[start + i*n], u);
        }
    }
    __shared__ float2 partial[8][32];
    partial[warp][lane] = make_float2(g, u);
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (unsigned j = 1; j < 8; ++j) {
            g += partial[j][lane].x;
            u += partial[j][lane].y;
        }
        out[(size_t)pair*n + col] = g * (1.f / (1.f + expf(-g))) * u;
    }
}

// Match CPU TopK for ties, signed zero and NaNs. Invalid lanes lose even
// to NaNs, so an all-NaN row still selects its lowest positions.
__device__ __forceinline__ bool precedes(float a, unsigned i, float b, unsigned j)
{
    if (i == ~0u) return false;
    if (j == ~0u) return true;
    if (isnan(a) != isnan(b)) return isnan(b);
    return a > b || (!(b > a) && i < j);
}

// One warp ranks a router row. Every valid lane has a unique rank.
extern "C" __global__ void route_topk(const float *logits, float *ids,
                                      unsigned experts, unsigned choices)
{
    const unsigned lane = threadIdx.x;
    const float value = lane < experts ? logits[(size_t)blockIdx.x*experts+lane] : 0.f;
    unsigned rank = 0;
    for (unsigned j = 0; j < experts; ++j) {
        const float other = __shfl_sync(0xffffffff, value, j);
        rank += precedes(other, j, value, lane);
    }
    if (lane < experts && rank < choices)
        ids[(size_t)blockIdx.x*choices+rank] = __uint_as_float(lane);
}

// Reuse the ranked indices. Sum in choice order like the host softmax.
extern "C" __global__ void route_weights(const float *logits, const float *ids,
                                        float *weights, unsigned experts, unsigned choices)
{
    const unsigned lane = threadIdx.x;
    const size_t offset = (size_t)blockIdx.x * choices;
    const unsigned id = lane < choices ? __float_as_uint(ids[offset+lane]) : 0;
    const float value = id < experts ? logits[(size_t)blockIdx.x*experts+id] : 0.f;
    const float largest = __shfl_sync(0xffffffff, value, 0);
    const float e = expf(value - largest);
    float sum = 0.f;
    for (unsigned j = 0; j < choices; ++j)
        sum += __shfl_sync(0xffffffff, e, j);
    if (lane < choices) weights[offset+lane] = e / sum;
}

__device__ __forceinline__ void warp_best(float &best, unsigned &index)
{
    for (unsigned d = 16; d; d >>= 1) {
        const unsigned i = __shfl_down_sync(0xffffffff, index, d);
        const float v = __shfl_down_sync(0xffffffff, best, d);
        if (precedes(v, i, best, index)) {
            best = v;
            index = i;
        }
    }
}

// One vocabulary row, with no global scratch or intermediate host read.
extern "C" __global__ void token_top1(const float *logits, float *out, unsigned vocab)
{
    const unsigned t = threadIdx.x;
    logits += (size_t)blockIdx.x * vocab;
    out += blockIdx.x;
    float best = 0.f;
    unsigned index = ~0u;
    for (size_t i = t; i < vocab; i += blockDim.x) {
        const float v = logits[i];
        if (precedes(v, (unsigned)i, best, index)) {
            best = v;
            index = (unsigned)i;
        }
    }
    warp_best(best, index);
    __shared__ unsigned indices[32];
    __shared__ float scores[32];
    if (t % 32 == 0) {
        indices[t/32] = index;
        scores[t/32] = best;
    }
    __syncthreads();
    if (t < 32) {
        best = scores[t];
        index = indices[t];
        warp_best(best, index);
        if (t == 0) out[0] = __uint_as_float(index);
    }
}

// Finish the product, rank experts and normalize the selected scores in
// one block. Keep the softmax sum in rank order.
extern "C" __global__ void router_select(const float *partial, float *ids,
                                         float *weights, unsigned experts, unsigned choices)
{
    const unsigned lane = threadIdx.x;
    float value = 0.f;
    if (lane < experts) {
        value = partial[lane];
        #pragma unroll
        for (unsigned i = 1; i < 32; ++i) value += partial[i*32+lane];
    }
    // Each warp ranks one candidate using one vote across the experts.
    const unsigned candidate = threadIdx.y;
    const float score = __shfl_sync(0xffffffff, value, candidate);
    const unsigned rank = __popc(__ballot_sync(0xffffffff,
        lane < experts && precedes(value, lane, score, candidate)));
    __shared__ float selected[32];
    if (!lane && rank < choices) {
        ids[rank] = __uint_as_float(candidate);
        selected[rank] = score;
    }
    __syncthreads();
    if (candidate) return;
    const float e = lane < choices ? expf(selected[lane] - selected[0]) : 0.f;
    float sum = 0.f;
    for (unsigned j = 0; j < choices; ++j)
        sum += __shfl_sync(0xffffffff, e, j);
    if (lane < choices) weights[lane] = e / sum;
}

// Routes sorted by device. Each original pair occurs exactly once. Use
// unsigned words so that copying Q8_1 codes preserves every bit.
extern "C" __global__ void expert_gather(const unsigned *x, const unsigned *order,
    unsigned *packed, unsigned count, unsigned width, unsigned used) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        packed[i] = x[(order[i / width] / used) * width + i % width];
}

extern "C" __global__ void expert_scatter(const float *packed, const unsigned *order,
    float *out, unsigned count, unsigned width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[order[i / width] * width + i % width] = packed[i];
}
