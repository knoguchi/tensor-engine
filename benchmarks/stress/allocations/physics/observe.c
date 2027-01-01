// CUPTI driver API observer for the standalone field benchmarks.
// Only enable on diagnostic runs. Do not include observer timings in medians.
#include <cupti.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_ulong allocations, syncs, last_sync;
static CUpti_SubscriberHandle subscriber;

static void CUPTIAPI observe(void *unused, CUpti_CallbackDomain domain,
                             CUpti_CallbackId id, const void *data) {
    (void)unused;
    (void)domain;
    const CUpti_CallbackData *call = data;
    if (call->callbackSite != CUPTI_API_EXIT ||
        *(const CUresult *)call->functionReturnValue != CUDA_SUCCESS)
        return;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize ||
        id == CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz) {
        ++syncs;
    } else {
        ++allocations;
        atomic_store(&last_sync, atomic_load(&syncs));
    }
}

static void report(void) {
    fprintf(stderr, "cuda_allocations,%lu,%lu,%lu\n",
            atomic_load(&allocations), atomic_load(&syncs), atomic_load(&last_sync));
}

#define CHECK(expr) do { if ((expr) != CUPTI_SUCCESS) abort(); } while (0)
#define ENABLE(name) CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, \
                                               CUPTI_DRIVER_TRACE_CBID_##name))

int InitializeInjection(void) {
    CHECK(cuptiSubscribe(&subscriber, observe, NULL));
    ENABLE(cuMemAlloc);
    ENABLE(cuMemAlloc_v2);
    ENABLE(cuMemAllocAsync);
    ENABLE(cuMemAllocAsync_ptsz);
    ENABLE(cuMemAllocFromPoolAsync);
    ENABLE(cuMemAllocFromPoolAsync_ptsz);
    ENABLE(cuMemAllocManaged);
    ENABLE(cuStreamSynchronize);
    ENABLE(cuStreamSynchronize_ptsz);
    if (atexit(report)) abort();
    return 1;
}
