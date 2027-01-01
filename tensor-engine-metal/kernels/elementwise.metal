// Elementwise operators on dense tensors, with one thread for each element.

// Codes match tensor_engine_runtime::dense::Elementwise.
struct Elementwise {
    uint op, width, aw, a_stride, bw, b_stride;
};

kernel void elementwise_f32(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Elementwise &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    uint row = i / p.width, col = i % p.width;
    float x = a[row * p.a_stride + col % p.aw];
    switch (p.op) {
        case 0: out[i] = x + b[row * p.b_stride + col % p.bw]; break;
        case 1: out[i] = x * b[row * p.b_stride + col % p.bw]; break;
        case 2: out[i] = exp(x); break;
        case 3: out[i] = sqrt(x); break;
        case 4: out[i] = 1.0f / x; break;
    }
}

// One-to-one indexing only. The freshly uploaded input has no other
// readers. Bind it once as read/write to avoid aliasing kernel arguments.
kernel void binary_upload_f32(
    device const float *resident [[buffer(0)]],
    device float *upload [[buffer(1)]],
    constant uint2 &params [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    float a = params.y ? upload[i] : resident[i];
    float b = params.y ? resident[i] : upload[i];
    upload[i] = params.x == 0 ? a + b : a * b;
}
