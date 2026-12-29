__device__ __forceinline__ float q81_dot(const signed char *x, const signed char *w,
                                         size_t size, size_t start, unsigned k) {
    float sum = 0.f;
    if (k%128 == 0) {
        #pragma unroll 2
        for (unsigned i = threadIdx.x*16; i < k; i += 512) {
            const int4 a = *reinterpret_cast<const int4 *>(x+i);
            const int4 b = *reinterpret_cast<const int4 *>(w+start+i);
            int dot = __dp4a(a.y,b.y,__dp4a(a.x,b.x,0));
            dot = __dp4a(a.w,b.w,__dp4a(a.z,b.z,dot));
            sum = fmaf(float(dot), activation_scale(x,k,i)*q8_scale(w,size,start+i),sum);
        }
    } else {
        for (unsigned i = threadIdx.x*8; i < k; i += 256) {
            const int2 a = *reinterpret_cast<const int2 *>(x+i);
            const int2 b = *reinterpret_cast<const int2 *>(w+start+i);
            const int dot = __dp4a(a.y,b.y,__dp4a(a.x,b.x,0));
            sum = fmaf(float(dot), activation_scale(x,k,i)*q8_scale(w,size,start+i),sum);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff,sum,d);
    return sum;
}

extern "C" __global__ void q81_vector(const signed char *x, const signed char *w,
                                      float *out, unsigned k, unsigned n) {
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (col >= n) return;
    const float v = q81_dot(x,w,(size_t)n*k,(size_t)col*k,k);
    if (!threadIdx.x) out[col] = v;
}

extern "C" __global__ void q81_selected(const signed char *x, const signed char *w,
                                        const float *ids, float *out, unsigned experts,
                                        unsigned divisor, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (expert >= experts || col >= n) return;
    const float v = q81_dot(x+(size_t)(pair/divisor)*(k/32*36),w,(size_t)experts*n*k,
                            ((size_t)expert*n+col)*k,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = v;
}

extern "C" __global__ void q81_gate_up(const signed char *x, const signed char *gate,
                                       const signed char *up, const float *ids, float *out,
                                       unsigned experts, unsigned k, unsigned n) {
    const unsigned pair = blockIdx.y, expert = __float_as_uint(ids[pair]);
    const unsigned col = blockIdx.x*blockDim.y + threadIdx.y;
    if (expert >= experts || col >= n) return;
    const size_t start = ((size_t)expert*n+col)*k, size = (size_t)experts*n*k;
    const float g = q81_dot(x,gate,size,start,k);
    const float u = q81_dot(x,up,size,start,k);
    if (!threadIdx.x) out[(size_t)pair*n+col] = swiglu(g,u);
}

// Decode's small K and V projections share the Q launch and input row.
extern "C" __global__ void q81_qkv(const signed char *x, const signed char *wq,
                                   const signed char *wk, const signed char *wv,
                                   float *q, float *k, float *v, unsigned e, unsigned stride) {
    const unsigned id = blockIdx.x*blockDim.y + threadIdx.y;
    const bool query = id < e, key = id < e+stride;
    const unsigned col = query ? id : key ? id-e : id-e-stride;
    const signed char *w = query ? wq : key ? wk : wv;
    float *out = query ? q : key ? k : v;
    const float value = q81_dot(x,w,(size_t)(query ? e : stride)*e,(size_t)col*e,e);
    if (!threadIdx.x) out[col] = value;
}
