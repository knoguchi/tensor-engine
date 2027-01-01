// Each SIMD group owns one column for the full recurrence. The four
// register slots per lane cover up to 128 rows, including partial stripes.
kernel void rank_one_scan(
    device const float *initial [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device const float *target [[buffer(2)]],
    device const float *query [[buffer(3)]],
    device const float *decay [[buffer(4)]],
    device const float *gain [[buffer(5)]],
    device float *state [[buffer(6)]],
    device float *output [[buffer(7)]],
    constant uint4 &shape [[buffer(8)]],
    uint3 id [[thread_position_in_grid]])
{
    const uint steps = shape.x, batch = shape.y, rows = shape.z, cols = shape.w;
    const uint lane = id.x, col = id.y, b = id.z;
    const uint first = b * rows * cols + col;
    float s[4] = {};
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint r = lane + 32 * i;
        if (r < rows) s[i] = initial[first + r * cols];
    }
    for (uint t = 0; t < steps; ++t) {
        const uint sample = t * batch + b;
        const uint j = sample * cols + col;
        float prediction = 0;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint r = lane + 32 * i;
            if (r < rows) {
                s[i] *= decay[sample];
                prediction += key[sample * rows + r] * s[i];
            }
        }
        const float residual = gain[sample] * (target[j] - simd_sum(prediction));
        float readout = 0;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint r = lane + 32 * i;
            if (r < rows) {
                s[i] += key[sample * rows + r] * residual;
                readout += query[sample * rows + r] * s[i];
            }
        }
        const float y = simd_sum(readout);
        if (lane == 0) output[j] = y;
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint r = lane + 32 * i;
        if (r < rows) state[first + r * cols] = s[i];
    }
}
