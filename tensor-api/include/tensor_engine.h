/*
 * C ABI of the Tensor Engine.
 *
 * Semantics and the memory contract are defined in
 * docs/tensor_core_semantics_specification_v0.1.md, sections 3 to 9.
 * Keep this file in step with tensor-api/src/lib.rs.
 */
#ifndef TENSOR_ENGINE_H
#define TENSOR_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Changes whenever a type or function below changes incompatibly. */
#define TE_ABI_VERSION 1u

/* Values of te_descriptor.dtype. */
enum {
    TE_FLOAT32 = 1,
    TE_FLOAT64 = 2
};

/* Return codes. New codes may be added; treat unknown ones as failure. */
enum {
    TE_OK = 0,
    TE_UNSUPPORTED_DTYPE = 1,
    TE_DTYPE_MISMATCH = 2,
    TE_UNSUPPORTED_RANK = 3,
    TE_SHAPE_MISMATCH = 4,
    TE_OUTPUT_MISMATCH = 5,
    TE_ROW_COUNT_MISMATCH = 6,
    TE_SIZE_OVERFLOW = 7,
    TE_INVALID_BUFFER = 8,
    TE_RESOURCE_EXHAUSTED = 9,
    TE_INTERNAL = 10,
    TE_INVALID_GRAPH = 11,
    TE_INPUT_MISMATCH = 12,
    TE_INDEX_OUT_OF_RANGE = 13
};

/* Type of one row. `shape` has `rank` entries; NULL only if rank is 0. */
typedef struct {
    uint32_t dtype;
    uint32_t rank;
    const uint64_t *shape;
} te_descriptor;

/*
 * Input rows of one type: dense, row-major, aligned to the element size,
 * and fully initialized. `data` holds one tensor if `is_constant` is
 * nonzero, and `rows` tensors otherwise. NULL only if `byte_len` is 0.
 */
typedef struct {
    te_descriptor descriptor;
    const void *data;
    uint64_t byte_len;
    uint64_t rows;
    uint8_t is_constant;
} te_batch;

/*
 * Caller-allocated space for `rows` tensors. It may be uninitialized and
 * must not overlap an input. NULL only if `byte_len` is 0.
 */
typedef struct {
    te_descriptor descriptor;
    void *data;
    uint64_t byte_len;
    uint64_t rows;
} te_batch_output;

/*
 * Output type of te_matmul for one row, and size of the whole output.
 *
 * Only the first `rank` entries of `shape` are used. `byte_len` is `rows`
 * times the size of one result tensor, so it is 0 if `rows` is 0. The output
 * holds `rows` tensors even if both inputs are constant.
 */
typedef struct {
    uint32_t dtype;
    uint32_t rank;
    uint64_t shape[2];
    uint64_t byte_len;
} te_matmul_result;

/* NUL-terminated UTF-8, truncated if necessary. */
typedef struct {
    char message[256];
} te_error;

/* Compare with TE_ABI_VERSION before calling anything else. */
uint32_t te_abi_version(void);

/*
 * Determines the output of te_matmul from the input types, without data.
 *
 * Call it once per combination of input shapes, allocate
 * `result->byte_len` bytes, then call te_matmul. With `rows` 0 it can be
 * used during planning, to check types only.
 *
 * Returns TE_OK, or another code on failure. `result` is then unwritten.
 * `error` is used as in te_matmul.
 */
int32_t te_matmul_resolve(const te_descriptor *lhs,
                          const te_descriptor *rhs,
                          uint64_t rows,
                          te_matmul_result *result,
                          te_error *error);

/*
 * Multiplies each row of `lhs` by the matching row of `rhs`.
 *
 * Returns TE_OK, or another code on failure. The output must then be
 * discarded. `error` may be NULL; otherwise its message is always set, and
 * is empty on success. No pointer is kept after the call. Thread-safe for
 * distinct `output` and `error` memory.
 */
int32_t te_matmul(const te_batch *lhs,
                  const te_batch *rhs,
                  const te_batch_output *output,
                  te_error *error);

#ifdef __cplusplus
}
#endif

#endif /* TENSOR_ENGINE_H */
