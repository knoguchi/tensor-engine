#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF

#ifdef USE_BFLOAT
using Element = bfloat;
#else
using Element = half;
#endif

// p = [operation, inner dimension, result width]. Each thread
// computes a complete dot product in ascending order along K.
kernel void native_half(device const Element *lhs [[buffer(0)]],
                        device const Element *rhs [[buffer(1)]],
                        device Element *out [[buffer(2)]],
                        constant uint *p [[buffer(3)]],
                        uint2 at [[thread_position_in_grid]]) {
    const ulong index = ulong(at.y) * p[2] + at.x;
    switch (p[0]) {
        case 0: out[index] = lhs[index] + rhs[index]; return;
        case 1: out[index] = lhs[index] - rhs[index]; return;
        case 2: out[index] = lhs[index] * rhs[index]; return;
    }

    const bool wide = p[0] == 4;
    Element sum = Element(0.0f);
    float wide_sum = 0.0f;
    for (uint j = 0; j < p[1]; ++j) {
        // Round the product before adding, even with a wider accumulator.
        const Element product = lhs[ulong(at.y) * p[1] + j] * rhs[ulong(j) * p[2] + at.x];
        if (wide) wide_sum += float(product);
        else sum += product;
    }
    out[index] = wide ? Element(wide_sum) : sum;
}
