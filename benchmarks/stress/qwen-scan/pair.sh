#!/usr/bin/env bash
set -eu
export TE_PTX=1 TE_PTX_STATS=1 TE_BLACK_CPU=8 TE_QWEN4_BF16_MIB=96
mkdir -p "${DEST:-pairs}"
for ((r=0;r<10;r++)); do
 for n in 32 128; do
    ids=()
    for ((i=0;i<n+16;i++)); do ids+=($(((4+17*i)%8191))); done
    order=(270 271)
    if ((r%2)); then order=(271 270); fi
    for v in "${order[@]}"; do
        exe=$2
        if [[ $v == 271 ]]; then exe=target/release/examples/qwen4; fi
        stem="${DEST:-pairs}"/$n-$r-$v
        echo "$stem"
        benchmarks/performance/on-black "$exe" "$1" "${ids[*]}" --ids --bench "$n" "${RUNS:-6}" --device cuda --device-mib 512 >$stem.out 2>$stem.err
    done
 done
done
