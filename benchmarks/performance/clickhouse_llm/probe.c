// Link into a private ClickHouse benchmark build with --wrap.
#include <tensor_engine.h>
#include <nvtx3/nvToolsExt.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <dlfcn.h>

#define ARGS const te_model *m, const te_batch *x, uint64_t n, const te_batch_output *y, uint64_t k
extern int32_t __real_te_model_execute(ARGS, te_error *);
extern int32_t __real_te_model_execute_on_device(ARGS, void *, te_error *);
static unsigned long long now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static int32_t execute(ARGS, void *stream, te_error *error, int device) {
    const char *trace = getenv("TE88_TRACE");
    int capture = trace && access(trace, F_OK) == 0;
    unsigned long long tokens = n && x[0].descriptor.rank ? x[0].descriptor.shape[0] : 0;
    if (capture)
        nvtxRangePushA(tokens > 1 ? "prefill" : "decode");
    unsigned long long start = now();
    int32_t code = device ? __real_te_model_execute_on_device(m,x,n,y,k,stream,error)
                          : __real_te_model_execute(m,x,n,y,k,error);
    unsigned long long end = now();
    if (capture)
        nvtxRangePop();
    const char *name = getenv("TE88_LOG");
    if (name) {
        FILE *f = fopen(name,"a");
        if (f) {
            te_memory mem = te_last_call_memory();
            fprintf(f,"%s,%llu,%llu,%llu,%d,%lu,%lu,%lu\n",device?"device":"host",tokens,start,end,code,
                    mem.host_bytes,mem.device_bytes,te_device_constant_bytes());
            fclose(f);
        }
    }
    return code;
}
int32_t __wrap_te_model_execute(ARGS, te_error *e) { return execute(m,x,n,y,k,NULL,e,0); }
int32_t __wrap_te_model_execute_on_device(ARGS, void *stream, te_error *e) { return execute(m,x,n,y,k,stream,e,1); }
