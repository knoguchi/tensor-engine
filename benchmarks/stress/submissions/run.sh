#!/usr/bin/env bash
# Run from the repository root on black with the Wide safetensors directory.
set -eu
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TE_BLACK_CPU=8
cargo build --offline --locked --release -p tensor-engine -p tensor-engine-llm \
    --features qwen4,cuda --lib --example qwen4
exec benchmarks/performance/on-black python3 -B benchmarks/stress/submissions/run.py "$@"
