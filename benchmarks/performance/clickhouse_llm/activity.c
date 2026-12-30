// CUDA 13 CUPTI activity collector for the isolated benchmark server.
#include <cupti.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static FILE *records;
static uint64_t CUPTIAPI stamp(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

static void CUPTIAPI request(uint8_t **p, size_t *bytes, size_t *max) {
    *bytes = 1024 * 1024;
    *p = calloc(1, *bytes);
    *max = 0;
}

static void CUPTIAPI completed(CUcontext context, uint32_t stream, uint8_t *p,
                               size_t size, size_t valid) {
    CUpti_Activity *event = NULL;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(p, valid, &event)) == CUPTI_SUCCESS) {
        if (event->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            CUpti_ActivityMemcpy6 *copy = (CUpti_ActivityMemcpy6 *) event;
            fprintf(records, "%lu,%lu,%u,%lu\n", copy->start, copy->end, copy->copyKind, copy->bytes);
        } else if (event->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            CUpti_ActivityKernel11 *k = (CUpti_ActivityKernel11 *) event;
            fprintf(records, "%lu,%lu,0,0\n", k->start, k->end);
        }
    }
    size_t lost = 0;
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED ||
        cuptiActivityGetNumDroppedRecords(context, stream, &lost) != CUPTI_SUCCESS || lost)
        fprintf(records, "incomplete\n");
    fflush(records);
    free(p);
}

static void finish(void) {
    cuptiActivityFlushAll(0);
    fflush(records);
}

int InitializeInjection(void) {
    records = fopen(getenv("TE88_ACTIVITY"), "w");
    if (!records || cuptiActivityRegisterTimestampCallback(stamp) ||
        cuptiActivityRegisterCallbacks(request, completed) ||
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY) ||
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) ||
        cuptiActivityFlushPeriod(100)) return 0;
    atexit(finish);
    return 1;
}
