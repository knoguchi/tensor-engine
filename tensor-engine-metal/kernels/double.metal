// IEEE binary64 encoded as unsigned words. Keep three extra bits through
// alignment and normalization. Bit zero also records any discarded ones.
constant ulong D_SIGN = 1ul<<63;
constant ulong D_INF = 0x7ff0000000000000ul;
constant ulong D_NAN = 0x7ff8000000000000ul;
constant ulong D_UNIT = 1ul<<52;

inline ulong d_shift(ulong x, uint n) {
    if (!n) return x;
    if (n>=64) return ulong(x!=0);
    return (x>>n) | ulong((x<<(64-n))!=0);
}
inline int d_high(ulong x) {
    return x>>32 ? 63-int(clz(uint(x>>32))) : 31-int(clz(uint(x)));
}
inline ulong d_mant(ulong x) {
    return (x&(D_UNIT-1)) | (x>=D_UNIT ? D_UNIT : 0ul);
}
inline int d_exp(ulong x) { return max(1,int(x>>52)); }

// e is biased. Round only after any shift into the subnormal range.
inline ulong d_pack(ulong sign, int e, ulong m) {
    if (e<1) {
        m=d_shift(m,uint(1-e));
        e=1;
    }
    if (e>=2047) return sign | D_INF;
    return sign | ((ulong(e-1)<<52) + round_even(m,3));
}

inline ulong d_add(ulong a, ulong b) {
    ulong x=a&~D_SIGN, y=b&~D_SIGN;
    if (x> D_INF || y>D_INF) return D_NAN;
    if (x<y) { ulong tmp=a; a=b; b=tmp; tmp=x; x=y; y=tmp; }
    bool unlike=((a^b)&D_SIGN)!=0;
    if (x==D_INF) return unlike && y==D_INF ? D_NAN : a;
    if (unlike && x==y) return 0;
    if (!y) return a;
    int e=d_exp(x);
    ulong u=d_mant(x)<<3, v=d_shift(d_mant(y)<<3,uint(e-d_exp(y)));
    ulong m=unlike ? u-v : u+v;
    int shift=55-d_high(m);
    if (shift<0) m=d_shift(m,1);
    else m<<=shift;
    return d_pack(a&D_SIGN,e-shift,m);
}

inline ulong d_mul(ulong a, ulong b) {
    ulong sign=(a^b)&D_SIGN, x=a&~D_SIGN, y=b&~D_SIGN;
    if (x>D_INF || y>D_INF) return D_NAN;
    if (x==D_INF || y==D_INF) return !x || !y ? D_NAN : sign|D_INF;
    if (!x || !y) return sign;
    ulong u=d_mant(x), v=d_mant(y);
    int l=52-d_high(u), r=52-d_high(v);
    ulong2 z=product53(u<<l,v<<r);
    int carry=int(z.y>>41);
    uint shift=49+carry;
    ulong m=(z.y<<(64-shift)) | d_shift(z.x,shift);
    return d_pack(sign,d_exp(x)+d_exp(y)-1023-l-r+carry,m);
}

// Align a full product and an addend at bit 126 of a two-word magnitude.
// Keep a carry bit above and sticky information below the aligned operands.
inline ulong2 d_align(ulong2 x, uint n) {
    if (!n) return x;
    if (n>=64) return ulong2(d_shift(x.y,n-64) | ulong(x.x!=0),0);
    return ulong2((x.y<<(64-n)) | d_shift(x.x,n),x.y>>n);
}
inline ulong d_fma(ulong a, ulong b, ulong c) {
    ulong x=a&~D_SIGN, y=b&~D_SIGN, z=c&~D_SIGN;
    if (!x || !y || !z || x>=D_INF || y>=D_INF) return d_add(d_mul(a,b),c);
    if (z>=D_INF) return z>D_INF ? D_NAN : c;
    ulong u=d_mant(x), v=d_mant(y), w=d_mant(z);
    int l=52-d_high(u), r=52-d_high(v), s=52-d_high(w);
    ulong2 p=product53(u<<l,v<<r);
    int carry=int(p.y>>41);
    uint shift=22-carry;
    p=ulong2(p.x<<shift,(p.y<<shift)|(p.x>>(64-shift)));
    ulong2 q=ulong2(0,w<<(10+s));
    int e=d_exp(x)+d_exp(y)-1023-l-r+carry, f=d_exp(z)-s;
    ulong sign=(a^b)&D_SIGN, other=c&D_SIGN;
    if (e<f || (e==f && p.y<q.y)) {
        ulong2 tmp=p; p=q; q=tmp;
        int t=e; e=f; f=t;
        ulong st=sign; sign=other; other=st;
    }
    q=d_align(q,uint(e-f));
    if (sign==other) {
        p.x+=q.x;
        p.y+=q.y+ulong(p.x<q.x);
    } else {
        p.y-=q.y+ulong(p.x<q.x);
        p.x-=q.x;
        if (!(p.x|p.y)) return 0;
    }
    int top=p.y ? 64+d_high(p.y) : d_high(p.x);
    ulong m=top>55 ? d_align(p,uint(top-55)).x : p.x<<(55-top);
    return d_pack(sign,e+top-126,m);
}

inline ulong d_combine(uint op, ulong a, ulong b) {
    if (op==2) return d_add(a,b);
    if (op==7) return d_mul(a,b);
    if ((a&~D_SIGN)>D_INF) return b;
    if ((b&~D_SIGN)>D_INF) return a;
    ulong x=a&D_SIGN ? ~a : a^D_SIGN;
    ulong y=b&D_SIGN ? ~b : b^D_SIGN;
    return (op==5 ? x>y : x<y) ? a : b;
}

// Preserve the CPU's interleaved accumulation order on contiguous lines.
inline ulong d_reduce(device const ulong *a, uint op, uint n, uint stride) {
    ulong init=op==2 ? 0ul : op==7 ? 0x3ff0000000000000ul : D_NAN;
    ulong result=init;
    uint i=0, lanes=op==2 ? 8 : 16;
    if (stride==1 && n>=lanes) {
        ulong sums[16];
        for (uint j=0;j<lanes;++j) sums[j]=init;
        for (; i<=n-lanes; i+=lanes)
            for (uint j=0;j<lanes;++j) sums[j]=d_combine(op,sums[j],a[i+j]);
        if (op==2) {
            result=d_add(sums[0],sums[4]);
            for (uint j=1;j<4;++j) result=d_add(result,d_add(sums[j],sums[j+4]));
        } else {
            for (uint j=0;j<lanes;++j) result=d_combine(op,result,sums[j]);
        }
    }
    for (;i<n;++i) result=d_combine(op,result,a[ulong(i)*stride]);
    return result;
}

kernel void soft_double(device const ulong *a [[buffer(0)]],
                        device const ulong *b [[buffer(1)]],
                        device ulong *out [[buffer(2)]],
                        constant WideParams &p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint op=p.space.op;
    if (op==2 || (op>=5 && op<=7)) {
        out[i]=d_reduce(a+ulong(i/p.m)*p.k*p.m+i%p.m,op,p.k,p.m);
    } else if (op==3 || op==8) {
        ulong3 base=locate(p.space,i/p.m/p.rows);
        ulong row=base.x+ulong(i/p.m%p.rows)*p.k;
        ulong col=base.y+i%p.m;
        ulong total=0;
        for (uint j=0;j<p.k;++j)
            total=d_fma(a[row+j],b[col+ulong(j)*p.m],total);
        out[i]=op==8 ? d_add(out[i],total) : total;
    } else {
        ulong3 pos=locate(p.space,i);
        ulong x=a[pos.x], y=b[pos.y];
        out[i]=op==1 ? d_mul(x,y) : d_add(x,op==4 ? y^D_SIGN : y);
    }
}
