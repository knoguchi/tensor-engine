// Tensors of any layout.

#include <metal_stdlib>
using namespace metal;

constant uint AXES = 8;

/// `Strided` of tensor_engine_runtime::strided: an iteration space, outermost
/// axis first, with the step of each operand along each axis. Offsets and steps
/// count elements.
struct Strided {
    ulong a_start, b_start, out_start;
    uint count, axes, op;
    uint dims[AXES], a[AXES], b[AXES], out[AXES];
};

/// Where element `i` of the space is in both operands and the output.
inline ulong3 locate(constant Strided &s, uint i)
{
    ulong3 at(s.a_start, s.b_start, s.out_start);
    for (int axis = int(s.axes) - 1; axis >= 0; axis--) {
        const uint position = i % s.dims[axis];
        i /= s.dims[axis];
        at += ulong(position) * ulong3(s.a[axis], s.b[axis], s.out[axis]);
    }
    return at;
}
