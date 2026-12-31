// Linked only into the two profiling builds. One request at a time.
// The two timestamp samples bracket a Metal compute pass, including any
// dispatches the backend emits for a fused operation.
#import <Metal/Metal.h>
#include <time.h>
#include <stdatomic.h>

enum { capacity = 2048 };
static id<MTLCounterSampleBuffer> samples;
static id<MTLDevice> device;
static atomic_uint used;
static char names[capacity][256];
static uint64_t cpu0, gpu0;
static FILE *trace;
static unsigned step;
static _Thread_local unsigned current;
static char kernels[capacity][512];

void trace_pipeline(const char *base) {
    char *names = kernels[current];
    if (*names) strlcat(names, "+", 512);
    if (strlcat(names, base, 512) >= 512) abort();
}

void trace_begin(void) {
    if (!samples) {
        device = MTLCreateSystemDefaultDevice();
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) abort();
        MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
        for (id<MTLCounterSet> set in device.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) d.counterSet = set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = 2 * capacity;
        NSError *error = nil;
        samples = [device newCounterSampleBufferWithDescriptor:d error:&error];
        if (!samples) { NSLog(@"%@", error); abort(); }
        trace = fopen(getenv("METAL_TRACE_CSV"), "w");
        if (!trace) abort();
        fprintf(trace, "step,pass,op,node,kernels,start_tick,end_tick,ns_per_tick,step_ns\n");
    }
    used = 0;
    uint64_t ignored;
    [device sampleTimestamps:&ignored gpuTimestamp:&gpu0];
    cpu0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

// Return an owned encoder to both the Rust and Objective-C callers.
void *trace_encoder(void *buffer, const char *op, const char *node) {
    unsigned i = atomic_fetch_add(&used, 1);
    if (i >= capacity || !samples) abort();
    current = i;
    kernels[i][0] = 0;
    snprintf(names[i], sizeof names[i], "%s,%s", op, node);
    id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)buffer;
    MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.sampleBufferAttachments[0].sampleBuffer = samples;
    desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2*i;
    desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2*i+1;
    return (__bridge_retained void *)[cmd computeCommandEncoderWithDescriptor:desc];
}

// Called only after output synchronization. Resolve once per token step.
void trace_end(void) {
    uint64_t cpu, gpu;
    cpu = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t ignored;
    [device sampleTimestamps:&ignored gpuTimestamp:&gpu];
    double ns = cpu-cpu0;
    unsigned n = used;
    if (!n || gpu <= gpu0 || cpu <= cpu0) abort();
    NSData *data = [samples resolveCounterRange:NSMakeRange(0, 2*n)];
    if (data.length != 2*n*sizeof(MTLCounterResultTimestamp)) abort();
    const MTLCounterResultTimestamp *t = data.bytes;
    for (unsigned i=0; i<n; ++i) {
        uint64_t a=t[2*i].timestamp, b=t[2*i+1].timestamp;
        if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) abort();
        fprintf(trace, "%u,%u,%s,%s,%llu,%llu,%.10g,%.0f\n", step,i,names[i],kernels[i],a,b,ns/(gpu-gpu0),ns);
    }
    fflush(trace);
    step++;
}
