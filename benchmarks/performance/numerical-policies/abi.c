#include "tensor_engine.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = 129, K = 256, N = 384 };
static float x[M * K], w[K * N], y[M * N];

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    int expected = atoi(argv[1]);
    te_error error;
    int rc = te_gpu_set_device(0, &error);
    if (rc) {
        printf("set_device %d %s\n", rc, error.message);
        return rc == expected ? 0 : 1;
    }
    const uint64_t xs[] = {K}, ws[] = {K, N}, ys[] = {N};
    uint32_t rng = 1;
    for (size_t i = 0; i < M * K; ++i) {
        rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
        x[i] = ((float)(rng >> 18) - 8192) / 13107;
    }
    rng = 1;
    for (size_t i = 0; i < K * N; ++i) {
        rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
        w[i] = ((float)(rng >> 18) - 8192) / 13107;
    }
    for (size_t i = 0; i < M * N; ++i) y[i] = -1000;
    const char graph[] = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))";
    te_shared weight = {{TE_FLOAT32, TE_PLAIN, 2, ws}, w, sizeof w};
    te_model *model = NULL;
    rc = te_model_load(graph, strlen(graph), &weight, 1, &model, &error);
    if (rc) {
        fprintf(stderr, "load %d %s\n", rc, error.message);
        return 1;
    }
    te_batch input = {{TE_FLOAT32, TE_PLAIN, 1, xs}, x, sizeof x, M, 0, NULL};
    te_batch_output output = {{TE_FLOAT32, TE_PLAIN, 1, ys}, y, sizeof y, M};
    rc = te_model_execute(model, &input, 1, &output, 1, &error);
    te_model_release(model);
    size_t changed = 0;
    for (size_t i = 0; i < M * N; ++i) changed += y[i] != -1000;
    printf("execute %d changed %zu", rc, changed);
    if (rc) printf(" %s", error.message);
    putchar('\n');
    return rc == expected && changed == (rc ? 0 : M * N) ? 0 : 1;
}
