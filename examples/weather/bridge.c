#include "tensor_engine.h"
#include <stdio.h>
#include <string.h>

// One row per domain. Float fields precede UInt32 neighbor maps.
te_model *load_graph(const char *source, int gpu, uint64_t n, int maps, const void **data, te_error *err) {
    te_model *model = NULL;
    if (te_abi_version() != TE_ABI_VERSION) {
        snprintf(err->message, sizeof err->message, "incompatible TE ABI");
        return NULL;
    }
    if (te_gpu_set_device(gpu ? 0 : -1, err)) return NULL;
    te_shared shared[maps];
    for (int i = 0; i < maps; ++i)
        shared[i] = (te_shared){{TE_UINT32, TE_PLAIN, 1, &n}, data[i], n*4};
    if (te_model_load(source, strlen(source), shared, maps, &model, err)) return NULL;
    return model;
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
    te_memory mem = te_last_call_memory();
    if (mem.host_bytes > peak[0]) peak[0] = mem.host_bytes;
    if (mem.device_bytes > peak[1]) peak[1] = mem.device_bytes;
    return status;
}
