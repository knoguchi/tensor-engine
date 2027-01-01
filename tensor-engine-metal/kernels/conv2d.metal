// The scalar layout matches strided::Call::Conv2d. Strides between logical
// rows are zero for shared inputs. Image and filter planes are contiguous.
struct Conv2d {
    uint count, images, channels, height, width;
    uint filters, kh, kw, oh, ow;
    uint top, left, sy, sx, dy, dx;
    uint groups, input_step, filter_step, reserved;
};

// Adjacent lanes walk the output width. Each lane reuses its input samples
// across two output channels without building an im2col matrix. Pairing
// starts anew in each group so a depthwise filter never crosses groups.
kernel void conv2d_f32(device const float *input [[buffer(0)]],
                       device const float *weights [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant Conv2d &p [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]]) {
    const uint channels = p.channels / p.groups;
    const uint filters = p.filters / p.groups;
    const uint pairs = (filters + 1) / 2;
    const uint line = at.y / p.oh;
    const uint image = line / pairs / p.groups;
    const uint row = image / p.images;
    const uint group = line / pairs % p.groups;
    const uint first = (line % pairs) * 2;
    const uint oc = group * filters + first;
    const bool second = first + 1 < filters;
    const uint y = (at.y % p.oh) * p.sy;
    const uint x = at.x * p.sx;
    const ulong plane = ulong(p.height) * p.width;
    const ulong filter_size = ulong(channels) * p.kh * p.kw;
    input += ulong(row) * p.input_step
        + (ulong(image % p.images) * p.channels + group * channels) * plane;
    weights += ulong(row) * p.filter_step + oc * filter_size;

    float a = 0.0f, b = 0.0f;
    for (uint c = 0; c < channels; ++c) {
        for (uint r = 0; r < p.kh; ++r) {
            const uint iy = y + r * p.dy;
            if (iy < p.top || iy - p.top >= p.height) continue;
            const ulong src = c * plane + ulong(iy - p.top) * p.width;
            const ulong base = (ulong(c) * p.kh + r) * p.kw;
            for (uint s = 0; s < p.kw; ++s) {
                const uint ix = x + s * p.dx;
                // A padded tap contributes nothing, even with a NaN weight.
                if (ix < p.left || ix - p.left >= p.width) continue;
                const float v = input[src + (ix - p.left)];
                a = fma(v, weights[base + s], a);
                if (second) b = fma(v, weights[filter_size + base + s], b);
            }
        }
    }
    const ulong dst = ((ulong(image) * p.filters + oc) * p.oh + at.y % p.oh) * p.ow + at.x;
    out[dst] = a;
    if (second) out[dst + ulong(p.oh) * p.ow] = b;
}
