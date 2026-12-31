// Shared CUDA and Metal graph kernel. Only the loads and stores use the
// external type. WideParams matches tensor_engine_runtime::strided::Wide.
#ifdef __METAL_VERSION__
#define WFN inline
#define WMEM device
#define WREF constant
typedef ulong WU;
typedef long WS;
#else
#define WFN __device__ inline
#define WMEM
#define WREF const
typedef unsigned long long WU;
typedef long long WS;
#endif
struct WideParams { Strided space; unsigned dtype, rows, k, m; };

// Unsigned limbs avoid signed overflow, including abs(INT64_MIN).
// A signed 192-bit accumulator covers an address space of full-width products.
struct WSum { WU lo, mid, hi; };
WFN WSum wterm(WSum s, WU x, WU y, bool sign) {
    bool nx = sign && (x >> 63), ny = sign && (y >> 63);
    if (nx) x = 0-x;
    if (ny) y = 0-y;
    WU xl = unsigned(x), yl = unsigned(y);
    WU a = xl*yl, b = (x>>32)*yl + (a>>32);
    WU c = xl*(y>>32) + unsigned(b);
    WU mid = (x>>32)*(y>>32) + (b>>32) + (c>>32);
    WU lo = x*y, hi = 0;
    if (nx != ny && (mid || lo)) {
        lo = 0-lo;
        mid = ~mid + (lo == 0);
        hi = ~WU(0);
    }
    WU z = s.lo + lo;
    WU t = s.mid + mid;
    WU u = t + (z < s.lo);
    return WSum{z, u, s.hi + hi + (t < s.mid) + (u < t)};
}
template<class T, class W, bool S>
WFN void wide_run(WMEM const T *a, WMEM const T *b, WMEM T *out,
                   WREF WideParams &p, unsigned i) {
    const unsigned op = p.space.op;
    const WU upper = (~WU(0)) >> (64-8*sizeof(T)+unsigned(S));
    const WU lower = S ? ~upper : 0;
    // Packed K panels. Keep all limbs resident, including through a
    // transient overflow of 128 bits followed by cancellation.
    if (op == 4 || op == 5) {
        WMEM WSum *acc = (WMEM WSum *)out;
        WSum s = {0,0,0};
        if (op == 5) s = acc[i];
        WU row = WU(i / p.m) * p.k;
        for (unsigned j=0; j<p.k; ++j)
            s = wterm(s, WU(a[row+j]), WU(b[WU(j)*p.m+i%p.m]), S);
        acc[i] = s;
        return;
    }
    WU x = 0, y = 0;
    if (op == 2) {
        x = WU(i/p.m)*p.k*p.m + i%p.m;
    } else {
        unsigned batch = op == 3 ? i / (p.rows*p.m) : i;
#ifdef __METAL_VERSION__
        ulong3 at = locate(p.space, batch);
        x = at.x; y = at.y;
#else
        size_t ix, iy, unused;
        locate(p.space, batch, ix, iy, unused);
        x = ix; y = iy;
#endif
    }
    if (op < 2 && sizeof(T) < 8) {
        W v = op == 0 ? W(a[x])+W(b[y]) : W(a[x])*W(b[y]);
        out[i] = v < W(lower) ? T(lower) : v > W(upper) ? T(upper) : T(v);
        return;
    }
    WSum s = {0,0,0};
    if (op == 3) {
        x += WU(i/p.m%p.rows)*p.k;
        y += i%p.m;
    }
    if (op < 2) {
        s = wterm(s, WU(a[x]), op == 0 ? 1 : WU(b[y]), S);
        if (op == 0) s = wterm(s, WU(b[y]), 1, S);
    } else {
        for (unsigned j=0; j<p.k; ++j) {
            WU lhs = WU(a[x + (op == 2 ? WU(j)*p.m : j)]);
            WU rhs = op == 2 ? 1 : WU(b[y + WU(j)*p.m]);
            s = wterm(s,lhs,rhs,S);
        }
    }
    if (S && (s.hi>>63)) {
        out[i] = s.hi != ~WU(0) || s.mid != ~WU(0) || s.lo < lower ? T(lower) : T(s.lo);
    } else {
        out[i] = s.hi || s.mid || s.lo > upper ? T(upper) : T(s.lo);
    }
}

#ifdef __METAL_VERSION__
kernel void wide_arithmetic(device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]], device uchar *out [[buffer(2)]],
    constant WideParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
#else
extern "C" __global__ void wide_arithmetic(const unsigned char *a,
    const unsigned char *b, unsigned char *out, WideParams p, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
#endif
#define WCASE(ID,T,W,S) case ID: wide_run<T,W,S>((WMEM const T*)a,(WMEM const T*)b,(WMEM T*)out,p,i); break
    switch (p.dtype) {
        WCASE(3,unsigned,WU,false);
        WCASE(5,signed char,short,true);
        WCASE(6,unsigned char,unsigned short,false);
        WCASE(7,short,int,true);
        WCASE(8,int,WS,true);
        WCASE(9,WS,WS,true);
        WCASE(10,unsigned short,unsigned,false);
        WCASE(11,WU,WU,false);
    }
}
#undef WCASE
#undef WFN
#undef WMEM
#undef WREF

// Cross-tile sums use two words per lane. No intermediate clamp or
// rounding to the external dtype. Each group owns a single lane.
#ifdef __METAL_VERSION__
#define PARTIAL_SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define PARTIAL_SHARED threadgroup
kernel void sum_partial(device const uchar *x [[buffer(0)]],
    device ulong *out [[buffer(1)]], constant uint *p [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])
{
    const unsigned dtype=p[0], len=p[1], inner=p[2];
#else
#define PARTIAL_SYNC __syncthreads()
#define PARTIAL_SHARED __shared__
extern "C" __global__ void sum_partial(const unsigned char *x, WU *out,
    unsigned dtype, unsigned len, unsigned inner)
{
    const unsigned i=blockIdx.x, t=threadIdx.x;
#endif
    const WU start=WU(i/inner)*len*inner+i%inner;
    const WU dest=WU(i/inner)*2*inner+i%inner;
    if (dtype==1) {
#ifdef __METAL_VERSION__
        threadgroup float3 a[256];
        float3 v(0,0,1);
        for (WU j=t;j<len;j+=256)
            v=sum_pair(v,float3(((device const float*)x)[start+j*inner],0,1));
        a[t]=v;
        for (unsigned d=128;d;d/=2) {
            PARTIAL_SYNC;
            if (t<d) a[t]=sum_pair(a[t],a[t+d]);
        }
        if (!t) {
            out[dest]=WU(as_type<uint>(a[0].x)) | (WU(as_type<uint>(a[0].y))<<32);
            out[dest+inner]=as_type<uint>(a[0].z);
        }
#else
        __shared__ double a[256];
        double v=0;
        for (WU j=t;j<len;j+=256) v+=((const float*)x)[start+j*inner];
        a[t]=v;
        for (unsigned d=128;d;d/=2) {
            PARTIAL_SYNC;
            if (t<d) a[t]+=a[t+d];
        }
        if (!t) {
            out[dest]=__double_as_longlong(a[0]);
            out[dest+inner]=0;
        }
#endif
        return;
    }
    PARTIAL_SHARED WU lo[256], hi[256];
    WU l=0,h=0;
#ifdef __METAL_VERSION__
#define READ(T) ((device const T*)x)[at]
#else
#define READ(T) ((const T*)x)[at]
#endif
    for (WU j=t;j<len;j+=256) {
        WU at=start+j*inner, v=0;
        switch (dtype) {
            case 3: v=READ(unsigned); break;
            case 5: v=READ(signed char); break;
            case 6: v=x[at]; break;
            case 7: v=READ(short); break;
            case 8: v=READ(int); break;
            case 9: v=READ(WS); break;
            case 10: v=READ(unsigned short); break;
            case 11: v=READ(WU); break;
        }
        l+=v;
        h+=(l<v);
        if (dtype!=11) h-=v>>63;
    }
#undef READ
    lo[t]=l; hi[t]=h;
    for (unsigned d=128;d;d/=2) {
        PARTIAL_SYNC;
        if (t<d) {
            lo[t]+=lo[t+d];
            hi[t]+=hi[t+d]+(lo[t]<lo[t+d]);
        }
    }
    if (!t) { out[dest]=lo[0]; out[dest+inner]=hi[0]; }
}
#undef PARTIAL_SYNC
#undef PARTIAL_SHARED
