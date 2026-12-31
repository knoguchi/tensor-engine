// Byte offsets and exception positions have been checked by codec::parts.
struct ColumnPart {
    uint mode, data, output, count, bits, extra, patches, exceptions;
    ulong params[5];
};
struct ColumnParams { uint width, is_signed, floating, reduce, count; };
struct Summary { ulong low, high, valid, nonzero; };

inline ulong col_read(device const uchar *p, uint n) {
    ulong x = 0;
    for (uint j=0; j<n; ++j) x |= ulong(p[j]) << (8*j);
    return x;
}
inline ulong col_mask(uint bits) { return ~0ul >> (64-bits); }

inline ulong unpack_alp(device const uchar *p, uint i, uint width, uint bits) {
    if (!bits) return 0;
    uint word = width*8, lanes = 1024/word;
    uint bit = i/lanes*bits, shift = bit%word;
    p += (bit/word*lanes + i%lanes)*width;
    ulong x = col_read(p,width) >> shift;
    if (shift+bits > word) x |= col_read(p+lanes*width,width) << (word-shift);
    return x & col_mask(bits);
}

// ALP decimals are zero or normal in both formats (10^-18 .. 2^63*10^18).
// Round each operation separately, including the original i64 -> binary64.
inline ulong round_even(ulong x, uint shift) {
    ulong q = x >> shift, rem = x & col_mask(shift);
    ulong mid = 1ul << (shift-1);
    return q + (rem > mid || (rem == mid && (q&1)));
}
inline ulong2 product53(ulong m, ulong b) {
    // Full 106-bit product in four 32-bit limbs.
    ulong a0 = uint(m), b0 = uint(b), a1 = m>>32, b1 = b>>32;
    ulong l = a0*b0, u = a1*b0 + (l>>32), v = a0*b1 + uint(u);
    ulong hi = a1*b1 + (u>>32) + (v>>32), lo = (v<<32) | uint(l);
    return ulong2(lo,hi);
}
inline ulong scale_alp(ulong m, ulong factor, thread int &e) {
    e += int(factor >> 52) - 1023;
    ulong b = (factor & col_mask(52)) | (1ul<<52);
    ulong2 product = product53(m,b);
    ulong lo = product.x, hi = product.y;
    uint carry = uint(hi>>41);
    e += int(carry);
    uint shift = 52+carry;
    ulong q = (hi<<(64-shift)) + round_even(lo,shift);
    if (q == (1ul<<53)) { ++e; q >>= 1; }
    return q;
}
inline ulong decimal_alp(ulong x, ulong scale, ulong inverse, uint width) {
    if (!x) return 0;
    ulong sign = x>>63, mag = sign ? 0ul-x : x;
    uint upper = uint(mag>>32);
    int e = upper ? 63-int(clz(upper)) : 31-int(clz(uint(mag)));
    ulong m = e>52 ? round_even(mag,uint(e-52)) : mag<<(52-e);
    if (m == (1ul<<53)) { ++e; m >>= 1; }
    m = scale_alp(m,scale,e);
    m = scale_alp(m,inverse,e);
    if (width == 4) return (sign<<31) | ((ulong(e+126)<<23) + round_even(m,29));
    return (sign<<63) | ((ulong(e+1022)<<52) + m);
}

inline ulong unpack_t64(device const uchar *p, uint i, device const ColumnPart &d) {
    p += i/64 * 8*d.bits;
    i %= 64;
    ulong stored=0;
    for (uint j=0; j<d.extra; ++j) stored |= ulong(p[64*j+i])<<(8*j);
    for (uint j=8*d.extra; j<d.bits; ++j) stored |= ulong((p[8*j+i/8]>>(i%8))&1)<<j;
    ulong flag = d.params[0];
    uint group = (stored&flag) != 0;
    ulong common = d.params[1+group];
    if (d.mode == 4) return stored | common;
    stored &= ~flag;
    for (ulong mask=d.params[3+group]; mask; mask &= mask-1) {
        if (stored&1) common |= mask & (0ul-mask);
        stored >>= 1;
    }
    return common;
}

inline ulong column_key(ulong x, constant ColumnParams &p) {
    ulong sign = 1ul<<(8*p.width-1);
    if (p.floating && (x&sign)) return ~x & col_mask(8*p.width);
    return p.floating || p.is_signed ? x^sign : x;
}
inline Summary combine_column(Summary a, Summary b, constant ColumnParams &p) {
    if (!a.valid) return b;
    if (!b.valid) return a;
    if (column_key(b.low,p)<column_key(a.low,p)) a.low=b.low;
    if (column_key(b.high,p)>column_key(a.high,p)) a.high=b.high;
    a.valid+=b.valid;
    a.nonzero+=b.nonzero;
    return a;
}
inline void reduce_column(Summary s, threadgroup Summary *scratch, uint t,
                          device Summary *dst, constant ColumnParams &p) {
    scratch[t]=s;
    for (uint step=128; step; step>>=1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t<step) scratch[t]=combine_column(scratch[t],scratch[t+step],p);
    }
    if (!t) *dst=scratch[0];
}

kernel void column(device const uchar *block [[buffer(0)]],
                   device const ColumnPart *parts [[buffer(1)]],
                   device uchar *dst [[buffer(2)]],
                   device Summary *partial [[buffer(3)]],
                   device atomic_uint *failure [[buffer(4)]],
                   constant ColumnParams &p [[buffer(5)]],
                   uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    device const ColumnPart &d=parts[g];
    device const uchar *src=block+d.data;
    threadgroup Summary scratch[256];
    threadgroup atomic_uint patch[1024];
    if (d.exceptions) {
        for (uint i=t; i<d.count; i+=256) atomic_store_explicit(patch+i,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=t; i<d.exceptions; i+=256) {
            uint at=d.patches+i*(2+p.width);
            // Last patch wins even for duplicate positions.
            atomic_fetch_max_explicit(patch+col_read(block+at,2),at+2,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Summary s={};
    for (uint i=t; i<d.count; i+=256) {
        if (d.mode==1) {
            if (!p.reduce) dst[i]=src[i];
            continue;
        }
        ulong x;
        if (d.mode==0) x=col_read(src+i*p.width,p.width);
        else if (d.mode==2) {
            ulong v=d.params[0]+unpack_alp(src,i,8,d.bits);
            x=decimal_alp(v,d.params[1],d.params[2],p.width);
        } else if (d.mode==3) {
            ulong index=unpack_alp(block+d.params[0],i,2,d.extra);
            if (index>=d.params[1]) {
                atomic_store_explicit(failure,1,memory_order_relaxed);
                index=0;
            }
            // Split ALP stores the dictionary immediately after the 15-byte header.
            x=(col_read(block+15+2*index,2)<<d.bits) | unpack_alp(src,i,p.width,d.bits);
        } else x=unpack_t64(src,i,d) & col_mask(8*p.width);
        if (d.exceptions) {
            uint pos=atomic_load_explicit(patch+i,memory_order_relaxed);
            if (pos) x=col_read(block+pos,p.width);
        }
        if (p.reduce) {
            ulong mag=p.floating ? x & col_mask(8*p.width-1) : x;
            if (p.floating && mag>(p.width==4 ? 0x7f800000ul : 0x7ff0000000000000ul)) continue;
            s=combine_column(s,Summary{x,x,1,ulong(mag!=0)},p);
        } else {
            for (uint j=0; j<p.width; ++j) dst[d.output+i*p.width+j]=uchar(x>>(8*j));
        }
    }
    if (p.reduce) reduce_column(s,scratch,t,partial+g,p);
}
kernel void merge_column(device const Summary *partial [[buffer(0)]],
                         device Summary *dst [[buffer(1)]],
                         constant ColumnParams &p [[buffer(2)]],
                         uint t [[thread_index_in_threadgroup]]) {
    threadgroup Summary scratch[256];
    Summary s={};
    for (uint i=t;i<p.count;i+=256) s=combine_column(s,partial[i],p);
    reduce_column(s,scratch,t,dst,p);
}
