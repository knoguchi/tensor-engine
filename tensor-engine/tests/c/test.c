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

/* y = exp(x) * w, for the rows [0, 0] and [0, 0]. */
static void test_model(void) {
    static const char graph[] =
        "(graph (shared w Float32 (2)) (per_row x Float32)"
        " (output (mul (exp x) w)))";
    const uint64_t shape[] = {2};
    const float x[] = {0, 0, 0, 0};
    float *w = (float *)malloc(2 * sizeof *w), *y;
    te_shared shared_input;
    te_batch input;
    te_batch_output output;
    te_model_result result;
    te_model *model = NULL;
    te_error error;

    CHECK(w != NULL);
    w[0] = 3;
    w[1] = 4;
    shared_input.descriptor.dtype = TE_FLOAT32;
    shared_input.descriptor.encoding = TE_PLAIN;
    shared_input.descriptor.rank = 1;
    shared_input.descriptor.shape = shape;
    shared_input.data = w;
    shared_input.byte_len = 2 * sizeof *w;
    CHECK(te_model_load(graph, 5, &shared_input, 1, &model, &error) ==
          TE_INVALID_GRAPH);
    CHECK(strlen(error.message) > 0 && model == NULL);
    CHECK(te_model_load(graph, sizeof graph - 1, &shared_input, 1, &model, &error) ==
          TE_OK);
    CHECK(te_model_input_count(model) == 1);
    CHECK(te_model_output_count(model) == 1);
    CHECK(te_model_input_dtype(model, 0) == TE_FLOAT32);
    CHECK(te_model_output_dtype(model, 0) == TE_FLOAT32);
    CHECK(te_model_output_dtype(model, 1) == 0);

    input.descriptor = shared_input.descriptor;
    input.data = x;
    input.byte_len = sizeof x;
    input.rows = 2;
    input.is_constant = 0;
    input.cache_key = NULL;
    CHECK(te_model_resolve(model, &input.descriptor, 1, 2, &result, 1,
                           &error) == TE_OK);
    CHECK(result.dtype == TE_FLOAT32 && result.rank == 1);
    CHECK(result.shape[0] == 2 && result.byte_len == sizeof x);
    CHECK(sizeof result.shape / sizeof result.shape[0] == TE_MAX_RANK);

    y = (float *)malloc((size_t)result.byte_len);
    CHECK(y != NULL);
    output.descriptor.dtype = result.dtype;
    output.descriptor.encoding = TE_PLAIN;
    output.descriptor.rank = result.rank;
    output.descriptor.shape = result.shape;
    output.data = y;
    output.byte_len = result.byte_len;
    output.rows = 2;
    CHECK(te_model_execute(model, &input, 1, &output, 1, &error) == TE_OK);
#ifdef TE_TEST_GPU
    CHECK(te_last_call_memory().device_bytes > 0);
#endif
    CHECK(error.message[0] == '\0');
    CHECK(y[0] == 3 && y[1] == 4 && y[2] == 3 && y[3] == 4);

    te_model_release(model);
    te_model_release(NULL);
    free(y);
    free(w);
}

/* 1, 2 and 3 as UInt8 in the codec T64: two bits a value. */
static void test_decode(void) {
    static const unsigned char data[] = {
        0x93, 42, 0, 0, 0, 3, 0, 0, 0, /* method, sizes */
        1,                             /* UInt8 */
        1, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, /* min, max */
        5, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0  /* bits 0, bits 1 */
    };
    unsigned char *values = (unsigned char *)malloc(3);
    te_encoded_block block;
    te_error error;

    CHECK(values != NULL);
    block.data = data;
    block.byte_len = sizeof data;
    block.output = values;
    block.output_len = 3;
    block.dtype = TE_UINT8;
    CHECK(te_decode(&block, 1, &error) == TE_OK);
    CHECK(values[0] == 1 && values[1] == 2 && values[2] == 3);
    block.dtype = TE_INT8;
    CHECK(te_decode(&block, 1, &error) == TE_OK);
    block.dtype = TE_UINT16;
    CHECK(te_decode(&block, 1, &error) == TE_DTYPE_MISMATCH);
    block.dtype = TE_UINT8;
    CHECK(te_decode(NULL, 0, NULL) == TE_OK);
    CHECK(te_decode(NULL, 1, &error) == TE_INVALID_BUFFER);
    block.byte_len = sizeof data - 1;
    CHECK(te_decode(&block, 1, &error) == TE_INVALID_BUFFER);
    CHECK(strlen(error.message) > 0);
    CHECK(te_decode_on_device(-1, &block, 1, NULL, 0, NULL, NULL, &error) != TE_OK);
    free(values);
}

static int32_t stop_at_second_step(void *context) {
    return ++*(int *)context == 2;
}

/* A state goes from step to step in the engine. */
static void test_loop(void) {
    static const char graph[] =
        "(graph (per_row x Float32) (loop 3 ((y x))"
        " (let* ((z (add y y))) (next z) (collect z))))";
    const uint64_t shape[] = {1};
    const float x = 1;
    float y[3];
    int calls = 0;
    te_batch value;
    te_model *model = NULL;
    te_tensor *input = NULL, *output = NULL;
    te_model_result type;
    te_error error;

    CHECK(te_model_load(graph, sizeof graph - 1, NULL, 0, &model, &error) == TE_OK);
    CHECK(te_model_has_loop(model) == 1 && te_model_has_loop(NULL) == 0);
    value.descriptor.dtype = TE_FLOAT32;
    value.descriptor.encoding = TE_PLAIN;
    value.descriptor.rank = 1;
    value.descriptor.shape = shape;
    value.data = &x;
    value.byte_len = sizeof x;
    value.rows = 1;
    value.is_constant = 0;
    value.cache_key = NULL;
    CHECK(te_tensor_create(&value, &input, &error) == TE_OK);
    CHECK(te_model_run(model, (const te_tensor *const *)&input, 1, &output, 1,
                       stop_at_second_step, &calls, &error) == TE_CANCELLED);
    CHECK(output == NULL);
    CHECK(te_model_run(model, (const te_tensor *const *)&input, 1, &output, 1,
                       NULL, NULL, &error) == TE_OK);
    te_model_release(model);
    te_tensor_release(input);

    type = te_tensor_type(output);
    CHECK(type.dtype == TE_FLOAT32 && type.rank == 1 && type.shape[0] == 3);
    CHECK(type.byte_len == sizeof y);
    CHECK(te_tensor_read(output, y, sizeof y, &error) == TE_OK);
    CHECK(y[0] == 2 && y[1] == 4 && y[2] == 8);
    te_readback *fence = NULL;
    CHECK(te_tensor_read_async(output, y, sizeof y - 1, &fence, &error) == TE_INVALID_BUFFER);
    memset(y, 0, sizeof y);
    CHECK(te_tensor_read_async(output, y, sizeof y, &fence, &error) == TE_OK);
    te_tensor_release(output);
    te_readback_wait(fence);
    CHECK(y[0] == 2 && y[1] == 4 && y[2] == 8);
    te_readback_wait(NULL);
    te_tensor_release(NULL);
}

int main(void) {
    const uint64_t vector[] = {2}, matrix[] = {2, 3};
    const float features[] = {1, 2, 3, 4};
    const float shared_inputs[] = {1, 2, 3, 4, 5, 6};
    const float expected[] = {9, 12, 15, 19, 26, 33};
    float *out;
    te_matmul_result result;
    te_error error;
    te_batch lhs, rhs;
    te_batch_output output;

    CHECK(te_abi_version() == TE_ABI_VERSION);

    lhs.descriptor.dtype = TE_FLOAT32;
    lhs.descriptor.encoding = TE_PLAIN;
    lhs.descriptor.rank = 1;
    lhs.descriptor.shape = vector;
    lhs.data = features;
    lhs.byte_len = sizeof features;
    lhs.rows = 2;
    lhs.is_constant = 0;
    lhs.cache_key = NULL;

    rhs.descriptor.dtype = TE_FLOAT32;
    rhs.descriptor.encoding = TE_PLAIN;
    rhs.descriptor.rank = 2;
    rhs.descriptor.shape = matrix;
    rhs.data = shared_inputs;
    rhs.byte_len = sizeof shared_inputs;
    rhs.rows = 2;
    rhs.is_constant = 1;
    rhs.cache_key = NULL;

    CHECK(te_matmul_resolve(&lhs.descriptor, &rhs.descriptor, 2, &result,
                            &error) == TE_OK);
    CHECK(result.rank == 1 && result.shape[0] == 3);
    CHECK(result.byte_len == sizeof expected);

    /* Heap memory, so that AddressSanitizer sees any overrun. */
    out = (float *)malloc((size_t)result.byte_len);
    CHECK(out != NULL);
    output.descriptor.dtype = result.dtype;
    output.descriptor.encoding = TE_PLAIN;
    output.descriptor.rank = result.rank;
    output.descriptor.shape = result.shape;
    output.data = out;
    output.byte_len = result.byte_len;
    output.rows = 2;

    CHECK(te_matmul(&lhs, &rhs, &output, &error) == TE_OK);
    CHECK(error.message[0] == '\0');
    CHECK(memcmp(out, expected, sizeof expected) == 0);

    rhs.descriptor.dtype = TE_FLOAT64;
    rhs.descriptor.encoding = TE_PLAIN;
    CHECK(te_matmul(&lhs, &rhs, &output, &error) == TE_DTYPE_MISMATCH);
    CHECK(strlen(error.message) > 0);
    CHECK(te_matmul(&lhs, &rhs, &output, NULL) == TE_DTYPE_MISMATCH);
    CHECK(te_matmul_resolve(&lhs.descriptor, &rhs.descriptor, 2, &result,
                            NULL) == TE_DTYPE_MISMATCH);

    free(out);
#ifdef TE_TEST_GPU
    CHECK(te_gpu_set_device(0, &error) == TE_OK);
#endif
    test_model();
    test_loop();
#ifdef TE_TEST_GPU
    CHECK(te_gpu_set_device(-1, &error) == TE_OK);
#endif
    test_decode();
    return 0;
}
