// Observe successful CUDA driver launches only in a separate profiling run.
#include <cupti.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_ulong kernels, graphs;
static CUpti_SubscriberHandle subscriber;

static void CUPTIAPI observe(void *unused, CUpti_CallbackDomain domain,
                             CUpti_CallbackId id, const void *data) {
    (void)unused;
    (void)domain;
    const CUpti_CallbackData *call = data;
    if (call->callbackSite != CUPTI_API_EXIT ||
        *(const CUresult *)call->functionReturnValue != CUDA_SUCCESS)
        return;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
        id == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz)
        ++graphs;
    else
        ++kernels;
}

static void report(void) {
    fprintf(stderr, "launches,%lu,%lu\n", atomic_load(&kernels), atomic_load(&graphs));
}

#define CHECK(expr) do { if ((expr) != CUPTI_SUCCESS) abort(); } while (0)
#define ENABLE(name) CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, \
                                               CUPTI_DRIVER_TRACE_CBID_##name))

int InitializeInjection(void) {
    CHECK(cuptiSubscribe(&subscriber, observe, NULL));
    ENABLE(cuLaunchKernel);
    ENABLE(cuLaunchKernel_ptsz);
    ENABLE(cuLaunchKernelEx);
    ENABLE(cuLaunchKernelEx_ptsz);
    ENABLE(cuGraphLaunch);
    ENABLE(cuGraphLaunch_ptsz);
    if (atexit(report)) abort();
    return 1;
}
