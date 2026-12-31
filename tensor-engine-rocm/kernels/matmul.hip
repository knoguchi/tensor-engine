#include "wave.h"

// Signed packed dot product for the Q8 vector kernel. Use the same four
// signed byte products on GPUs without a native dot instruction.
__device__ inline int te_dot4(unsigned x, unsigned y, int acc) {
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        acc += (int)(signed char)(x >> (8*i)) * (int)(signed char)(y >> (8*i));
    return acc;
}
#define __dp4a te_dot4
#include "matmul.cu"
