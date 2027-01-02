// One immutable model, one input and a private reusable output per caller.
#include "tensor_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static te_model *model;
static int rows = 1024;
static float weights[512][512], x[1024][512];
static const uint64_t shape[] = {512, 512};

int start(const char *graph) {
    te_error err;
    const char *size = getenv("TE_BENCH_ROWS");
    if (size && strcmp(size, "1") == 0) rows = 1;
    for (int i = 0; i < 512; ++i) weights[i][i] = 1;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < 512; ++j) x[i][j] = i + (rows == 1);
    te_shared w = {{TE_FLOAT32, TE_PLAIN, 2, shape}, weights, sizeof weights};
    if (te_gpu_set_device(0, &err) ||
        te_model_load(graph, strlen(graph), &w, 1, &model, &err)) {
        fprintf(stderr, "%s\n", err.message);
        return -1;
    }
    return 0;
}

#ifdef TE_QUEUE_TEST
int cancel_request(float *y, const te_query *query) {
    te_error err;
    te_descriptor row = {TE_FLOAT32, TE_PLAIN, 1, shape};
    te_batch input = {row, x, rows * sizeof x[0], rows, 0, NULL};
    te_batch_output output = {row, y, rows * sizeof x[0], rows};
    return te_model_execute_cancellable(model, &input, 1, &output, 1, query, &err);
}
#endif

int request(float *y) {
    te_error err;
    te_descriptor row = {TE_FLOAT32, TE_PLAIN, 1, shape};
    te_batch input = {row, x, rows * sizeof x[0], rows, 0, NULL};
    te_batch_output output = {row, y, rows * sizeof x[0], rows};
    if (te_model_execute(model, &input, 1, &output, 1, &err)) {
        fprintf(stderr, "%s\n", err.message);
        return -1;
    }
    double total = 0;
    for (int i = 0; i < rows; ++i) total += y[i * 512];
    return total == (rows == 1 ? 1 : 523776) ? (int)total : -1;
}

void finish(void) { te_model_release(model); }
