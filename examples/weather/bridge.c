#include "tensor_engine.h"
#include <stdio.h>
#include <string.h>

// One row per domain. Float fields precede UInt32 neighbor maps.
te_model *load_weather_graph(const char *source, int gpu, uint64_t n, int constants, int maps, const void **data, te_error *err) {
    te_model *model = NULL;
    if (te_abi_version() != TE_ABI_VERSION) {
        snprintf(err->message, sizeof err->message, "incompatible TE ABI");
        return NULL;
    }
    if (te_gpu_set_device(gpu ? 0 : -1, err)) return NULL;
    te_shared shared[constants + maps];
    for (int i = 0; i < constants + maps; ++i)
        shared[i] = (te_shared){{i < constants ? TE_FLOAT32 : TE_UINT32, TE_PLAIN, 1, &n}, data[i], n*4};
    if (te_model_load(source, strlen(source), shared, constants + maps, &model, err)) return NULL;
    return model;
}

static void record_peak(uint64_t *peak) {
    te_memory mem = te_last_call_memory();
    if (mem.host_bytes > peak[0]) peak[0] = mem.host_bytes;
    if (mem.device_bytes > peak[1]) peak[1] = mem.device_bytes;
}

int step(te_model *model, uint64_t n, int fields, int results,
         const void **data, void **dest, uint64_t *peak, te_error *err) {
    te_batch in[fields];
    te_batch_output out[results];
    te_descriptor desc = {TE_FLOAT32, TE_PLAIN, 1, &n};
    for (int i = 0; i < fields; ++i) {
        in[i] = (te_batch){desc, data[i], n*4, 1, 0, NULL};
    }
    for (int i = 0; i < results; ++i)
        out[i] = (te_batch_output){desc, dest[i], n*4, 1};
    int status = te_model_execute(model, in, fields, out, results, err);
    record_peak(peak);
    return status;
}

int field(uint64_t n, const void *data, te_tensor **out, te_error *err) {
    te_descriptor desc = {TE_FLOAT32, TE_PLAIN, 1, &n};
    te_batch value = {desc, data, n*4, 1, 0, NULL};
    return te_tensor_create(&value, out, err);
}

int resident_step_with_read(te_model *model, int fields, int results,
                  const te_tensor **inputs, te_tensor **outputs,
                  const te_tensor *read, void *dest, uint64_t bytes,
                  uint64_t *peak, te_error *err) {
    te_readback *fence = NULL;
    if (read) {
        int status = te_tensor_read_async(read, dest, bytes, &fence, err);
        if (status) return status;
    }
    int status = te_model_run(model, inputs, fields, outputs, results, NULL, NULL, err);
    te_readback_wait(fence);
    record_peak(peak);
    return status;
}
