/* Hardware check for the selected Metal or CUDA backend. */
#include "tensor_engine.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static te_error err;
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%d %s: %s\n", __LINE__, #expr, err.message); exit(1); } } while (0)

static void check(const char *name, const char *source, uint32_t type,
                  const void *input, const void *expected, uint64_t budget,
                  uint32_t reason) {
    uint64_t shape[] = {2, 2};
    te_descriptor desc = {type, TE_PLAIN, 2, shape};
    uint64_t bytes = type == TE_FLOAT64 ? 32 : 16;
    te_batch x = {desc, NULL, 0, 1, 0, NULL};
    uint64_t data[4] = {0};
    te_batch_output y = {desc, data, bytes, 1};
    te_model *model = NULL;
    te_backend_report info;
    te_backend_step steps[16];
    CHECK(te_model_load(source, strlen(source), NULL, 0, &model, &err) == TE_OK);
    CHECK(te_model_preflight(model, &x, 1, 2, budget, &info, NULL, 0, &err) == TE_ROW_COUNT_MISMATCH);
    CHECK(te_model_preflight(model, &x, 1, 1, budget, &info, NULL, 0, &err) == TE_OK);
    CHECK(info.steps > 0 && info.steps <= 16);
    CHECK(te_model_preflight(model, &x, 1, 1, budget, &info, steps, info.steps-1, &err) == TE_OUTPUT_MISMATCH);
    CHECK(te_model_preflight(model, &x, 1, 1, budget, &info, steps, 16, &err) == TE_OK);
    CHECK((info.cpu_steps > 0) == (reason != 0));
    printf("%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64,
        name, info.steps, info.cpu_steps, info.upload_bytes, info.download_bytes, info.peak_bytes);
    for (uint64_t i=0; i<info.steps; ++i) {
        CHECK(!steps[i].fallback || steps[i].fallback == reason);
        printf("%s%s=%s", i ? " " : ",", steps[i].op, steps[i].fallback ? "CPU" : "GPU");
    }
    puts("");
    if (!strcmp(name,"expression")) CHECK(info.steps == 1 && steps[0].fused);
    if (!strcmp(name,"conversion")) {
        CHECK(steps[0].input_dtype == TE_FLOAT32 && steps[0].dtype == TE_FLOAT64);
        CHECK(steps[1].input_dtype == TE_FLOAT64 && steps[1].dtype == TE_FLOAT32);
    }
    x.data = input;
    x.byte_len = bytes;
    memset(data, 0xa5, sizeof data);
    int status = te_model_execute_checked(model, &x, 1, &y, 1, budget, 1, &err);
    if (reason) {
        CHECK(status == TE_RESOURCE_EXHAUSTED);
        CHECK(strstr(err.message, "node") != NULL);
        CHECK(te_last_call_memory().device_bytes == 0);
        for (size_t i=0; i<sizeof data; ++i) CHECK(((unsigned char *)data)[i] == 0xa5);
        CHECK(te_model_execute_checked(model, &x, 1, &y, 1, budget, 0, &err) == TE_OK);
    } else CHECK(status == TE_OK);
    CHECK(memcmp(data, expected, bytes) == 0);
    CHECK(te_last_call_memory().device_bytes == info.peak_bytes);
    te_model_release(model);
}

int main(void) {
    const double x[] = {1, 2, 3, 4}, twice[] = {2, 4, 6, 8};
    const float f[] = {1, 2, 3, 4}, square[] = {1, 4, 9, 16}, cube[] = {1, 8, 27, 64};
    const uint64_t bits[] = {UINT64_C(0x7ff8000000001234), UINT64_C(0x8000000000000000), 1, UINT64_C(0xfff0000000000000)};
    const uint64_t transposed[] = {bits[0],bits[2],bits[1],bits[3]};
#ifdef __APPLE__
    uint32_t fp64 = TE_CPU_UNSUPPORTED;
#else
    uint32_t fp64 = TE_STEP_GPU;
#endif
    CHECK(te_gpu_set_device(0, &err) == TE_OK);
    puts("case,steps,cpu_steps,upload_bytes,download_bytes,peak_bytes,placement");
    check("transpose","(graph (per_row x Float64) (output (transpose x 1 0)))",TE_FLOAT64,bits,transposed,1024,0);
    check("arithmetic","(graph (per_row x Float64) (let* ((t (transpose x 1 0))) (output (transpose (add t t) 1 0))))",TE_FLOAT64,x,twice,1024,fp64);
    check("conversion","(graph (per_row x Float32) (output (convert (convert x Float64) Float32)))",TE_FLOAT32,f,f,1024,fp64);
    check("expression","(graph (per_row x Float32) (output (mul (mul x x) x)))",TE_FLOAT32,f,cube,1024,0);
    check("fits","(graph (per_row x Float32) (output (mul x x)))",TE_FLOAT32,f,square,32,0);
    check("short","(graph (per_row x Float32) (output (mul x x)))",TE_FLOAT32,f,square,31,TE_CPU_BUDGET);
    CHECK(te_gpu_set_device(-1, &err) == TE_OK);
    const char *source = "(graph (per_row x Float32) (output (mul x x)))";
    te_model *model = NULL;
    CHECK(te_model_load(source, strlen(source), NULL, 0, &model, &err) == TE_OK);
    uint64_t shape[] = {4};
    te_batch batch = {{TE_FLOAT32, TE_PLAIN, 1, shape}, NULL, 0, 1, 0, NULL};
    te_backend_report report;
    CHECK(te_model_preflight(model, &batch, 1, 1, 32, &report, NULL, 0, &err) == TE_RESOURCE_EXHAUSTED);
    te_model_release(model);
    return 0;
}
