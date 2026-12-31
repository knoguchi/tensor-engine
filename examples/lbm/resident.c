// Keep the nine distributions on the selected device between observations.
#include "tensor_engine.h"
#include <string.h>
#include <stdio.h>

int solve(const char *graph, int gpu, uint64_t n, const uint32_t *links,
          const float *inlet, const float *initial, float *sample,
          int steps, int interval, int (*observe)(int), te_error *err) {
    if (te_abi_version() != TE_ABI_VERSION) {
        snprintf(err->message, sizeof err->message, "ABI mismatch");
        return -1;
    }
    uint64_t nine = 9;
    te_descriptor type = {TE_FLOAT32, TE_PLAIN, 1, &n};
    te_shared shared[] = {
        {{TE_UINT32, TE_PLAIN, 1, &n}, links, n*4},
        {{TE_FLOAT32, TE_PLAIN, 1, &nine}, inlet, 9*4}
    };
    te_batch start = {type, initial, n*4, 1, 0, NULL};
    te_model *model = NULL;
    te_tensor *state = NULL;
    int status = 0;
    if ((status = te_gpu_set_device(gpu ? 0 : -1, err))) return status;
    if ((status = te_model_load(graph, strlen(graph), shared, 2, &model, err))) return status;
    if ((status = te_tensor_create(&start, &state, err))) goto done;
    for (int i = 1; i <= steps; i++) {
        const te_tensor *inputs[] = {state};
        te_tensor *next;
        status = te_model_run(model, inputs, 1, &next, 1, NULL, NULL, err);
        if (status) break;
        te_tensor_release(state);
        state = next;
        if (gpu && i == 1 && !te_last_call_memory().device_bytes) {
            snprintf(err->message, sizeof err->message, "no device allocation");
            status = -1;
            break;
        }
        if (i % interval == 0 || i == steps) {
            status = te_tensor_read(state, sample, n*4, err);
            if (status) break;
            if (observe(i)) {
                status = -1;
                snprintf(err->message, sizeof err->message, "observer failed");
                break;
            }
        }
    }
done:
    te_tensor_release(state);
    te_model_release(model);
    return status;
}
