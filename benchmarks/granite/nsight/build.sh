#!/usr/bin/env bash
set -euo pipefail
# Run from the directory containing the disposable checkout named work.
root=$PWD
cd work
touch .nsight-scratch
python3 ../instrument.py
S=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$B/CMakeCache.txt")
c++ -O3 -std=c++17 -I/usr/local/cuda/include -c ../ranges.cpp -o ../ranges.o
c++ -std=c++17 -O3 benchmarks/granite/llama.cpp ../ranges.o -I"$S/include" -I"$S/ggml/include" \
    -L"$B/bin" -Wl,-rpath,"$B/bin" -lllama -lggml -lggml-base -o ../llama
cargo rustc --release --locked -p tensor-engine-llm --features cuda --example granite -- \
    -C link-arg="$root/ranges.o" -C link-arg=-lstdc++
cp target/release/examples/granite ../engine
