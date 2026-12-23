/* Checks the header against the library. Valid as both C and C++. */
#include "tensor_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                              \
    do {                                                              \
        if (!(condition)) {                                           \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);   \
            exit(1);                                                  \
        }                                                             \
    } while (0)

int main(void) {
    const uint64_t vector[] = {2}, matrix[] = {2, 3};
    const float features[] = {1, 2, 3, 4};
    const float weights[] = {1, 2, 3, 4, 5, 6};
    const float expected[] = {9, 12, 15, 19, 26, 33};
    float *out;
    te_matmul_result result;
    te_error error;
    te_batch lhs, rhs;
    te_batch_output output;

    CHECK(te_abi_version() == TE_ABI_VERSION);

    lhs.descriptor.dtype = TE_FLOAT32;
    lhs.descriptor.rank = 1;
    lhs.descriptor.shape = vector;
    lhs.data = features;
    lhs.byte_len = sizeof features;
    lhs.rows = 2;
    lhs.is_constant = 0;

    rhs.descriptor.dtype = TE_FLOAT32;
    rhs.descriptor.rank = 2;
    rhs.descriptor.shape = matrix;
    rhs.data = weights;
    rhs.byte_len = sizeof weights;
    rhs.rows = 2;
    rhs.is_constant = 1;

    CHECK(te_matmul_resolve(&lhs.descriptor, &rhs.descriptor, 2, &result,
                            &error) == TE_OK);
    CHECK(result.rank == 1 && result.shape[0] == 3);
    CHECK(result.byte_len == sizeof expected);

    /* Heap memory, so that AddressSanitizer sees any overrun. */
    out = (float *)malloc((size_t)result.byte_len);
    CHECK(out != NULL);
    output.descriptor.dtype = result.dtype;
    output.descriptor.rank = result.rank;
    output.descriptor.shape = result.shape;
    output.data = out;
    output.byte_len = result.byte_len;
    output.rows = 2;

    CHECK(te_matmul(&lhs, &rhs, &output, &error) == TE_OK);
    CHECK(error.message[0] == '\0');
    CHECK(memcmp(out, expected, sizeof expected) == 0);

    rhs.descriptor.dtype = TE_FLOAT64;
    CHECK(te_matmul(&lhs, &rhs, &output, &error) == TE_DTYPE_MISMATCH);
    CHECK(strlen(error.message) > 0);
    CHECK(te_matmul(&lhs, &rhs, &output, NULL) == TE_DTYPE_MISMATCH);
    CHECK(te_matmul_resolve(&lhs.descriptor, &rhs.descriptor, 2, &result,
                            NULL) == TE_DTYPE_MISMATCH);

    free(out);
    return 0;
}
