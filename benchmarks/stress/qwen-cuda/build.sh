#!/bin/bash
set -eu
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
L=$HOME/p/llama.cpp
python3 instrument.py
gcc -I/usr/local/cuda/include -xc -fPIC -c -o marker.o - <<'C'
#include <nvtx3/nvToolsExt.h>
void te_push(const char*s){nvtxRangePushA(s);}
void te_pop(void){nvtxRangePop();}
C
ar rcs libmarker.a marker.o
g++ -O3 -std=c++17 -I/usr/local/cuda/include -include nvtx3/nvToolsExt.h -I$L/include -I$L/ggml/include benchmarks/granite/llama.cpp -L$L/build-cuda13/bin -Wl,-rpath-link,$L/build-cuda13/bin -lllama -lggml -lggml-base -ldl -o llama
RUSTFLAGS="-L native=$PWD -l static=marker -l dl" cargo build --offline --locked --release -p tensor-engine-llm --features qwen4,cuda --example qwen4
