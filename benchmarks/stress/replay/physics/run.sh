#!/usr/bin/env bash
# From the repo root, after building the CUDA C library in release mode.
set -eu
case ${1:-} in
    direct) export TE_CUDA_REGION_REPLAY=0 ;;
    replay) export TE_CUDA_REGION_REPLAY=1 ;;
    *) echo "Usage: $0 direct|replay" >&2; exit 2 ;;
esac
export TE_CUDA_REGION_TRACE=1
dest=target/physics-replay/$1
mkdir -p "$dest"
sim=benchmarks/performance/cross-platform/simulations.py
for suite in simulations long; do
    if [[ $suite == long ]]; then export TE_LONG=1; else export TE_LONG=0; fi
    python3 "$sim" fixtures
    benchmarks/performance/on-black python3 "$sim" measure cuda >"$dest/$suite.log" 2>"$dest/$suite.trace"
    for ext in bin csv npz; do
        cp "target/$suite/black-cuda.$ext" "$dest/$suite.$ext"
    done
    grep 'cuda_regions,' "$dest/$suite.trace" || true
done
