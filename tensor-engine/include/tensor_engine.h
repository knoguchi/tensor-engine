/*
 * C ABI of the Tensor Engine.
 *
 * See docs/c-api.md in this crate for the calling convention and examples.
 * Keep this file in step with tensor-engine/src/lib.rs.
 */
#ifndef TENSOR_ENGINE_H
#define TENSOR_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Changes whenever a type or function below changes incompatibly. */
#define TE_ABI_VERSION 3u

/* Values of te_descriptor.dtype: what an element is. */
enum {
    TE_FLOAT32 = 1,
    TE_FLOAT64 = 2,
    TE_UINT32 = 3, /* also indices */
    /*
     * Also the right operand of a product with TE_FLOAT32, which rounds the left
     * operand to 8 bits too, 32 elements of a row at a time.
     */
    TE_INT8 = 5,
    TE_UINT8 = 6,
    TE_INT16 = 7,
    TE_INT32 = 8,
    TE_INT64 = 9,
    TE_UINT16 = 10,
    TE_UINT64 = 11
};

/* Values of te_descriptor.encoding: how the elements are stored. */
enum {
    TE_PLAIN = 0, /* one after another */
    /*
     * TE_FLOAT32 rounded to 8 bits, for matrices on the right of a product, which
     * rounds the left operand like with TE_INT8. A block of 34 bytes is a
     * little-endian half precision scale and 32 int8_t; an element is the scale
     * times its int8_t. Blocks divide the columns of a matrix, and the columns
     * are contiguous: unlike plain tensors, these are column-major. The number
     * of rows is a multiple of 32.
     */
    TE_Q8_0 = 1,
    /* TE_FLOAT32 elements stored as native-endian uint16_t words. */
    TE_FLOAT16_STORAGE = 2,
    TE_BFLOAT16_STORAGE = 3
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
    TE_INDEX_OUT_OF_RANGE = 13,
    TE_CANCELLED = 14,
    TE_NUMERICAL_MISMATCH = 15
};

/* Type of one row. `shape` has `rank` entries; NULL only if rank is 0. */
typedef struct {
    uint32_t dtype;
    uint32_t encoding;
    uint32_t rank;
    const uint64_t *shape;
} te_descriptor;

/*
 * Input rows of one type: dense, row-major except for TE_Q8_0, aligned to
 * the element size (TE_Q8_0: not aligned), and fully initialized. `data` holds one tensor if `is_constant` is
 * nonzero, and `rows` tensors otherwise. NULL only if `byte_len` is 0.
 */
typedef struct {
    te_descriptor descriptor;
    const void *data;
    uint64_t byte_len;
    uint64_t rows;
    uint8_t is_constant;
    /*
     * Identity of a constant: 16 bytes, equal only for equal contents, valid
     * for the call. NULL if none. Only a constant may have one.
     */
    const uint8_t *cache_key;
} te_batch;

/*
 * Caller-allocated space for `rows` tensors. It may be uninitialized and
 * must not overlap an input, a shared input or any other output. NULL only if `byte_len` is 0.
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

/* Weight of a model: one tensor, otherwise like te_batch. */
typedef struct {
    te_descriptor descriptor;
    const void *data;
    uint64_t byte_len;
} te_shared;

/* Highest rank of inputs, shared inputs, and outputs of a model. */
#define TE_MAX_RANK 8

/* Output of te_model_execute. The fields are as in te_matmul_result. */
typedef struct {
    uint32_t dtype;
    uint32_t encoding;
    uint32_t rank;
    uint64_t shape[TE_MAX_RANK];
    uint64_t byte_len;
} te_model_result;

/* A graph with its shared inputs. Immutable. */
typedef struct te_model te_model;

/*
 * One tensor that the engine keeps, in host memory or on the device that
 * computed it. Immutable, so several threads may use it at once.
 */
typedef struct te_tensor te_tensor;

/* NUL-terminated UTF-8, truncated if necessary. */
typedef struct {
    char message[256];
} te_error;

/* Compare with TE_ABI_VERSION before calling anything else. */
uint32_t te_abi_version(void);

/*
 * Selects a device for models with shared inputs and keyed products.
 * Linux with cuda or rocm accepts a CUDA or HIP ordinal. macOS with metal accepts 0 for
 * the default Metal device. A negative index selects CPU on any build.
 * A failed selection leaves the previous device in place. Stream and
 * raw device pointer functions require CUDA or ROCm. Pass hipStream_t in place of CUstream for ROCm.
 * Returns 0 on success.
 *
 * Waits for a graph that is running on the previous device.
 */
int32_t te_gpu_set_device(int32_t index, te_error *error);

/*
 * Like te_gpu_set_device, but the work runs on `cu_stream`, a CUstream of the primary context of the device `index`, which
 * the caller owns. Work queued on the stream before a product runs before it,
 * in stream order. The stream must stay valid until the device is replaced by
 * another call to te_gpu_set_device or te_gpu_set_stream, or until the process
 * exits. A negative `index` is an error here: use te_gpu_set_device with -1 to
 * return to the CPU. Release tensors that te_model_run made on the stream
 * before destroying it. Returns 0 on success.
 */
int32_t te_gpu_set_stream(int32_t index, void *cu_stream, te_error *error);

/*
 * Drops the device copy of the constant with the 16-byte `identity`, so that
 * the device memory of it is freed. Later products with the identity upload
 * the constant again, so the identity must not be used after this call.
 * Without a device, or when the device keeps no copy of it, this does
 * nothing. Returns 0 on success.
 */
int32_t te_forget_constant(const uint8_t *identity, te_error *error);

/* Bytes in host memory and in the memory of the device. */
typedef struct {
    uint64_t host_bytes;
    uint64_t device_bytes;
} te_memory;

/*
 * The most working memory that the last te_matmul, te_model_execute, te_model_run
 * or their variant on the device used at once on this thread, also if it failed:
 * intermediate results, copies of inputs and outputs in the other memory, and
 * workspace of the kernels. The states of a loop are part of it.
 *
 * It leaves out the memory of the caller, the tensors that te_model_run returns
 * outside of a loop once they are complete, and what stays for the next calls:
 * te_device_constant_bytes, and the rearranged copies of te_model_load. Bytes are
 * those that the engine asked for, without the overhead of the allocators.
 */
te_memory te_last_call_memory(void);

/*
 * Device memory of the shared inputs and constants that the engine keeps there
 * for the next calls, of all models in the process. It changes when a call
 * uploads or evicts one, with te_model_release and te_forget_constant, and when
 * another device is selected. Does not wait for the device.
 */
uint64_t te_device_constant_bytes(void);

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

/*
 * Like te_matmul, but `lhs->data` and `output->data` are addresses in the
 * memory of the selected device, and nothing goes through host memory. `rhs`
 * is a constant in host memory with a cache key, which is copied to the device
 * once. The elements are TE_FLOAT32 or TE_FLOAT64. `lhs` is not constant.
 *
 * The product is queued on `cu_stream`, a CUstream of the primary context of
 * the device. The call does not wait for it: the device memory must stay valid
 * until the stream is done with it. `rhs` is read only during the call.
 *
 * It never runs on the CPU. Without a selected device it fails.
 */
int32_t te_matmul_on_device(const te_batch *lhs,
                            const te_batch *rhs,
                            const te_batch_output *output,
                            void *cu_stream,
                            te_error *error);

/*
 * A block of the codec ALP or T64 as ClickHouse stores it, from the method byte
 * in its header on, and where its values go. `output_len` is the size of the
 * values, as in the header.
 *
 * `dtype` is what the values are read as: a type of the width that the block has,
 * TE_FLOAT32 or TE_FLOAT64 for ALP, and an integer for T64. Otherwise it fails.
 * The sign may differ, since T64 stores Enum8 and Enum16 without one.
 */
typedef struct {
    const void *data;
    uint64_t byte_len;
    void *output;
    uint64_t output_len;
    uint32_t dtype;
} te_encoded_block;

/*
 * Decodes blocks in host memory, one after another, on the calling thread.
 *
 * Returns TE_OK, or another code if a block is corrupted, of another type or of another codec.
 * All outputs must then be discarded.
 */
int32_t te_decode(const te_encoded_block *blocks,
                  uint64_t count,
                  te_error *error);

/*
 * The bytes of device memory that te_decode_on_device needs as `scratch`. Reads
 * none of that memory. 0 on failure, and without CUDA or ROCm support.
 */
uint64_t te_decode_scratch_bytes(const te_encoded_block *blocks,
                                 uint64_t count);

/*
 * Like te_decode, but in the memory of the selected device with the ordinal `index`.
 * `blocks` is an array in host memory, with addresses in device memory of any
 * alignment. `scratch` is device memory aligned to 8 bytes.
 *
 * The work is queued on `cu_stream`, a CUstream of the primary context of the
 * device, and the call does not wait for it: the device memory must stay valid
 * until the stream is done with it. Work queued there before may still write the
 * blocks. `blocks` is read only during the call.
 *
 * `failures` is device memory with a number for each block. Once the stream is
 * done it is 0 for a block that is decoded, and not 0 for one that is corrupted,
 * of another type or of another codec. Such a block changes nothing outside of its output.
 *
 * It needs no selected device, and does not wait for other calls.
 */
int32_t te_decode_on_device(int32_t index,
                            const te_encoded_block *blocks,
                            uint64_t count,
                            void *scratch,
                            uint64_t scratch_len,
                            uint32_t *failures,
                            void *cu_stream,
                            te_error *error);

/*
 * Prepares a graph for execution.
 *
 * `graph` is a UTF-8 S-expression of `graph_len` bytes, without a terminator.
 * Bind shared inputs to shared inputs in declaration order. The graph language
 * guide ships with tensor-engine-ir.
 *
 * The call does not copy the shared inputs. Their `data` must stay valid and unmodified
 * until te_model_release. Nothing else is kept after the call.
 *
 * The first products on the CPU with 12 rows or more keep a rearranged copy of
 * their TE_FLOAT32 and TE_FLOAT64 matrices, which makes the next ones faster.
 * A model can thus take as much memory as its shared inputs, until it is
 * released.
 *
 * Returns TE_OK, or another code on failure. `*model` is then unwritten.
 * `error` is used as in te_matmul, here and in the functions below.
 */
int32_t te_model_load(const char *graph,
                      uint64_t graph_len,
                      const te_shared *shared_inputs,
                      uint64_t shared_count,
                      te_model **model,
                      te_error *error);

/* Number of inputs of a model, without its shared inputs. */
uint64_t te_model_input_count(const te_model *model);

uint64_t te_model_output_count(const te_model *model);

/*
 * 1 if the graph has a loop, and 0 otherwise. The shapes of the outputs of a loop
 * depend on the data, so only te_model_run accepts it.
 */
uint8_t te_model_has_loop(const te_model *model);

/* Element type, which is known without the shapes. 0 if there is no such
 * input or output. */
uint32_t te_model_input_dtype(const te_model *model, uint64_t index);

uint32_t te_model_output_dtype(const te_model *model, uint64_t index);

/* How the elements are stored, likewise. 0, which is TE_PLAIN, if there is no
 * such input or output. */
uint32_t te_model_input_encoding(const te_model *model, uint64_t index);

uint32_t te_model_output_encoding(const te_model *model, uint64_t index);

/*
 * Determines the outputs of te_model_execute from the input types, without
 * data. Writes `result_count` results, which must be the number of outputs.
 *
 * Returns TE_OK, or another code on failure. `results` is then unwritten.
 */
int32_t te_model_resolve(const te_model *model,
                         const te_descriptor *inputs,
                         uint64_t input_count,
                         uint64_t rows,
                         te_model_result *results,
                         uint64_t result_count,
                         te_error *error);

/* A dimension in te_model_output_shapes that is not known. */
#define TE_UNKNOWN_DIM UINT64_MAX

/*
 * Determines the ranks of the outputs before the shapes of all inputs are
 * known, also for a graph with a loop.
 *
 * A dimension of `inputs` can be TE_UNKNOWN_DIM. So is a dimension of a result
 * that depends on it, or on the number of steps of a loop. `byte_len` of the
 * results is 0. Writes `result_count` results, which must be the number of
 * outputs. Fails if the rank of a state changes from step to step.
 *
 * Returns TE_OK, or another code on failure. `results` is then unwritten.
 */
int32_t te_model_output_shapes(const te_model *model,
                               const te_descriptor *inputs,
                               uint64_t input_count,
                               te_model_result *results,
                               uint64_t result_count,
                               te_error *error);

/*
 * Reads the types of the shared inputs that a graph declares, to bind data that
 * comes without a shape to te_model_load.
 *
 * Writes their number to `count`. `results` may be NULL to get only that.
 * Otherwise it has space for `result_count` values, which must be that number.
 * Fails if a shared input is declared without a shape.
 *
 * Returns TE_OK, or another code on failure. `results` is then unwritten.
 */
int32_t te_graph_shared_inputs(const char *graph,
                               uint64_t graph_len,
                               te_model_result *results,
                               uint64_t result_count,
                               uint64_t *count,
                               te_error *error);

/*
 * Computes the outputs for every row.
 *
 * Returns TE_OK, or another code on failure. All outputs must then be
 * discarded. A model may be used by several threads at once, with distinct
 * `outputs` and `error` memory.
 */
int32_t te_model_execute(const te_model *model,
                         const te_batch *inputs,
                         uint64_t input_count,
                         const te_batch_output *outputs,
                         uint64_t output_count,
                         te_error *error);

/* One cancellation handle per execution. Cancel may run on another
 * thread. Release only after execution and any cancel calls finish.
 * After TE_CANCELLED discard every output. Active CUDA work drains before
 * the call returns. CPU and caller-owned-stream paths check at call boundaries.
 */
typedef struct te_query te_query;
te_query *te_query_create(void);
void te_query_cancel(const te_query *query);
void te_query_release(te_query *query);
int32_t te_model_execute_cancellable(const te_model *model,
                                     const te_batch *inputs,
                                     uint64_t input_count,
                                     const te_batch_output *outputs,
                                     uint64_t output_count,
                                     const te_query *query,
                                     te_error *error);

/* Explicit cold, host-to-host graph execution on the selected GPU.
 * Supports models without shared inputs. No loops or weight caching.
 * The budget in bytes is capped by the available device allowance.
 * UINT64_MAX uses all available space. Zero forces CPU computation.
 */
enum { TE_STEP_GPU = 0, TE_CPU_UNSUPPORTED = 1, TE_CPU_BUDGET = 2 };
typedef struct {
    uint64_t steps, cpu_steps, upload_bytes, download_bytes, peak_bytes;
} te_backend_report;

typedef struct {
    uint64_t node, upload_bytes, download_bytes;
    uint32_t input_dtype, dtype, fallback, fused;
    char op[32];
} te_backend_step;

/* Reads only descriptors, rows and is_constant. Pass NULL steps for
 * totals, then optionally supply room for summary->steps records.
 * Transfers per step exclude final exports. Totals include them.
 * node is zero-based. input_dtype is the first operand type or 0.
 */
int32_t te_model_preflight(const te_model *model, const te_batch *inputs,
                           uint64_t input_count, uint64_t rows, uint64_t budget,
                           te_backend_report *summary, te_backend_step *steps,
                           uint64_t capacity, te_error *error);

/* Rechecks placement under the device lock. If require_device is nonzero,
 * reject any CPU operation before submitting work or writing outputs.
 * Views and host I/O are allowed. Other errors can leave partial outputs.
 */
int32_t te_model_execute_checked(const te_model *model, const te_batch *inputs,
                                 uint64_t input_count, const te_batch_output *outputs,
                                 uint64_t output_count, uint64_t budget,
                                 uint8_t require_device, te_error *error);

/*
 * Like te_model_execute, but `data` of the outputs, and of the inputs that are
 * not constant, is an address in the memory of the selected device, and these
 * values do not go through host memory. Constant inputs are in host memory.
 * All inputs (including constants) and outputs must have the same logical
 * row count. A mismatch returns TE_ROW_COUNT_MISMATCH before GPU work.
 *
 * The inputs are read after the work queued on `cu_stream`, a CUstream of the
 * primary context of the device, and the outputs are ready for the work queued
 * on it after the call. The device memory must stay valid until the stream is
 * done.
 *
 * It never computes on the CPU. It fails without a selected device, and with an
 * operation that the device does not support. See
 * te_model_check_on_device. Rows that need too much device memory together are
 * computed in parts.
 */
int32_t te_model_execute_on_device(const te_model *model,
                                   const te_batch *inputs,
                                   uint64_t input_count,
                                   const te_batch_output *outputs,
                                   uint64_t output_count,
                                   void *cu_stream,
                                   te_error *error);

/*
 * Returns TE_OK if te_model_execute_on_device supports all operations of the
 * model for inputs of these types, none of which is constant.
 */
int32_t te_model_check_on_device(const te_model *model,
                                 const te_descriptor *inputs,
                                 uint64_t input_count,
                                 te_error *error);

/*
 * Copies one tensor from the caller. `value->rows` must be 1. Release the
 * result with te_tensor_release.
 *
 * Returns TE_OK, or another code on failure. `*tensor` is then unwritten.
 */
int32_t te_tensor_create(const te_batch *value,
                         te_tensor **tensor,
                         te_error *error);

/* Type, shape and size of a tensor. All fields are 0 for NULL. */
te_model_result te_tensor_type(const te_tensor *tensor);

/*
 * Copies the elements to `data`, which has room for `byte_len` bytes, the
 * exact size of the tensor. Waits for the device if the tensor is there.
 */
int32_t te_tensor_read(const te_tensor *tensor,
                       void *data,
                       uint64_t byte_len,
                       te_error *error);

/*
 * Schedule a read of an immutable result alongside the next GPU work.
 * A NULL fence argument requests a synchronous read. On success a non-NULL
 * argument receives a fence, possibly NULL for an immediate copy (CPU/CUDA/ROCm).
 * The source may be released. Keep data allocated and untouched until
 * te_readback_wait returns, including on cancellation of subsequent work.
 * Waiting completes the copy even if no other commands were submitted.
 */
typedef struct te_readback te_readback;
int32_t te_tensor_read_async(const te_tensor *tensor, void *data, uint64_t byte_len,
                             te_readback **fence, te_error *error);
/* Consume exactly once. NULL is ignored. */
void te_readback_wait(te_readback *fence);

/* Frees a tensor that no call is using. NULL is ignored. */
void te_tensor_release(te_tensor *tensor);

/*
 * Like te_model_execute for one row, with tensors that the engine keeps.
 * Writes `output_count` new tensors, which the caller releases.
 *
 * With a device, the outputs stay in its memory. Passing one to a later call,
 * of this or another model, copies nothing. This suits values that go from
 * step to step and that the caller does not look at.
 *
 * The outputs of a loop are in host memory. `is_cancelled` may be NULL. Otherwise
 * it is called with `context` before each step of a loop, on this thread. If it
 * returns a value other than 0, the call ends with TE_CANCELLED. It must not
 * throw, or use the model.
 *
 * Returns TE_OK, or another code on failure. `outputs` is then unwritten.
 */
int32_t te_model_run(const te_model *model,
                     const te_tensor *const *inputs,
                     uint64_t input_count,
                     te_tensor **outputs,
                     uint64_t output_count,
                     int32_t (*is_cancelled)(void *context),
                     void *context,
                     te_error *error);

/* Frees a model that no call is using. NULL is ignored. */
void te_model_release(te_model *model);

#ifdef __cplusplus
}
#endif

#endif /* TENSOR_ENGINE_H */
