// Keep a compensated pair and a power-of-two scale. Scaling only near
// overflow lets a later opposite term bring a large sum back into range.
inline float3 sum_pair(float3 a, float3 b) {
    float scale = max(a.z,b.z);
    float2 x = a.xy * (a.z/scale), y = b.xy * (b.z/scale);
    float s = x.x + y.x;
    if (isinf(s) && isfinite(x.x) && isfinite(y.x)) {
        x *= 0.5f;
        y *= 0.5f;
        scale *= 2;
        s = x.x + y.x;
    }
    if (!isfinite(s)) return float3(s,0,scale);
    float v = s - x.x;
    float error = ((x.x - (s-v)) + (y.x-v)) + (x.y+y.y);
    float hi = s+error;
    return float3(hi,error-(hi-s),scale);
}

inline float3 sum_lanes(float3 x, uint lanes) {
    for (uint d=lanes/2; d; d/=2)
        x = sum_pair(x, simd_shuffle_xor(x,ushort(d)));
    return x;
}
