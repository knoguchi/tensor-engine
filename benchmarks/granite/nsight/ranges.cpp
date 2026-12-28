#include <cstddef>
#include <nvtx3/nvToolsExt.h>

extern "C" void begin_step(size_t step) {
    nvtxRangePushA(step == 0 ? "prefill" : step == 64 ? "decode64" : "decode");
}

extern "C" void end_step() {
    nvtxRangePop();
}
