// Lanes in a row share CSR entries and read adjacent columns of each
// dense row. Empty rows write zero without touching the dense operand.
kernel void csr_matmul_f32(device const uint *offsets [[buffer(0)]],
                           device const uint *indices [[buffer(1)]],
                           device const float *values [[buffer(2)]],
                           device const float *rhs [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant uint &width [[buffer(5)]],
                           uint2 at [[thread_position_in_grid]]) {
    float sum = 0.0f;
    const uint end = offsets[at.y + 1];
    for (uint p = offsets[at.y]; p < end; ++p) {
        sum = fma(values[p], rhs[ulong(indices[p]) * width + at.x], sum);
    }
    out[ulong(at.y) * width + at.x] = sum;
}
