// Measure a resident TE loop on a 256 x 96 domain.
#ifndef STEPS
#define STEPS 32
#endif
#ifndef INTERVAL
#define INTERVAL 8
#endif
#ifndef TRIALS
#define TRIALS 10
#endif
#if INTERVAL <= 0 || STEPS <= 0 || STEPS % INTERVAL != 0 || TRIALS <= 0
#error "Use positive counts and a whole number of collection intervals"
#endif
#include "tensor_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(call) do { if ((call) != TE_OK) { fprintf(stderr, "%s\n", err.message); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc != 3 || te_abi_version() != TE_ABI_VERSION) return 1;
    int gpu = !strcmp(argv[1], "cuda") || !strcmp(argv[1], "metal");
    if (!gpu && strcmp(argv[1], "cpu")) return 1;
    int stride = atoi(argv[2]);
    if (stride != 1 && stride != INTERVAL) return 1;
    enum { N = 256*96*9 };
    static uint32_t links[N];
    static float inlet[9], initial[N];
    char graph[16384] = {0};
    FILE *source = fopen(stride == 1 ? "all.te" : "sampled.te", "rb");
    FILE *input = fopen("initial.bin", "rb");
    if (!source || !input || !fread(graph, 1, sizeof(graph)-1, source)
        || fread(links, sizeof(*links), N, input) != N
        || fread(inlet, sizeof(float), 9, input) != 9
        || fread(initial, sizeof(float), N, input) != N) return 1;
    fclose(input);
    fclose(source);

    uint64_t n = N, nine = 9;
    te_error err = {0};
    te_shared shared[] = {
        {{TE_UINT32, TE_PLAIN, 1, &n}, links, sizeof links},
        {{TE_FLOAT32, TE_PLAIN, 1, &nine}, inlet, sizeof inlet}
    };
    te_batch start = {{TE_FLOAT32, TE_PLAIN, 1, &n}, initial, sizeof initial, 1, 0, NULL};
    te_model *model;
    te_tensor *x;
    CHECK(te_gpu_set_device(gpu ? 0 : -1, &err));
    CHECK(te_model_load(graph, strlen(graph), shared, 2, &model, &err));
    CHECK(te_tensor_create(&start, &x, &err));
    const te_tensor *inputs[] = {x};
    for (int trial = 0; trial <= TRIALS; ++trial) {
        struct timespec begin, end;
        te_tensor *out;
        clock_gettime(CLOCK_MONOTONIC, &begin);
        CHECK(te_model_run(model, inputs, 1, &out, 1, NULL, NULL, &err));
        clock_gettime(CLOCK_MONOTONIC, &end);
        te_memory peak = te_last_call_memory();
        if (gpu != (peak.device_bytes != 0)) return 1;
        if (trial) {
            double ms = (end.tv_sec-begin.tv_sec)*1000.0 + (end.tv_nsec-begin.tv_nsec)/1e6;
            printf("%s,%d,%d,%.6f,%llu,%llu\n", argv[1], stride, trial, ms,
                (unsigned long long)peak.host_bytes, (unsigned long long)peak.device_bytes);
        }
        if (trial == TRIALS) {
            size_t bytes = sizeof(initial) * (STEPS / stride);
            float (*history)[N] = malloc(bytes);
            if (!history) return 1;
            CHECK(te_tensor_read(out, history, bytes, &err));
            FILE *file = fopen("checkpoints.bin", "wb");
            if (!file) return 1;
            for (int t = INTERVAL; t <= STEPS; t += INTERVAL)
                if (fwrite(history[t/stride-1], sizeof(float), N, file) != N) return 1;
            free(history);
            if (fclose(file)) return 1;
        }
        te_tensor_release(out);
    }
    te_tensor_release(x);
    te_model_release(model);
    return 0;
}
