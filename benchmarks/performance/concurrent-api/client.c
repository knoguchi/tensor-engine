// One immutable model, one input and a private reusable output per caller.
#include "tensor_engine.h"
#include <stdio.h>
#include <string.h>

static te_model *model;
static float weights[512][512], x[1024][512];
static const uint64_t shape[] = {512, 512};

int start(const char *graph) {
    te_error err;
    for (int i = 0; i < 512; ++i) weights[i][i] = 1;
    for (int i = 0; i < 1024; ++i)
        for (int j = 0; j < 512; ++j) x[i][j] = i;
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
    te_batch input = {row, x, sizeof x, 1024, 0, NULL};
    te_batch_output output = {row, y, sizeof x, 1024};
    return te_model_execute_cancellable(model, &input, 1, &output, 1, query, &err);
}
#endif

int request(float *y) {
    te_error err;
    te_descriptor row = {TE_FLOAT32, TE_PLAIN, 1, shape};
    te_batch input = {row, x, sizeof x, 1024, 0, NULL};
    te_batch_output output = {row, y, sizeof x, 1024};
    if (te_model_execute(model, &input, 1, &output, 1, &err)) {
        fprintf(stderr, "%s\n", err.message);
        return -1;
    }
    double total = 0;
    for (int i = 0; i < 1024; ++i) total += y[i * 512];
    return total == 523776 ? 523776 : -1;
}

void finish(void) { te_model_release(model); }
