#!/bin/bash
set -eu
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=$HOME/p/llama.cpp/build-cuda13/bin:/usr/local/cuda/lib64
trace() {
    local name=$1
    shift
    benchmarks/performance/on-black nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none -f true --export=sqlite -o "$name" "$@" >"$name.out" 2>"$name.err"
}
for n in 32 128; do
    ids=()
    for ((i=0;i<n+16;i++)); do ids+=($(((4+17*i)%8191))); done
    trace llama$n ./llama wide/reference.gguf cuda-native 2 "$n" "${ids[@]}"
    trace te$n ./target/release/examples/qwen4 wide "${ids[*]}" --ids --bench "$n" 3 --device cuda --device-mib 512
done
