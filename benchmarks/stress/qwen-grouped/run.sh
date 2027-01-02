#!/usr/bin/env bash
# Run from the release tree on black, with the Wide directory as $1.
set -euo pipefail
export TE_BLACK_CPU=8 TE_PTX_STATS=1
modes=(fp bf bfptx bfgraph fpgraph bfptxgraph)
mkdir -p logs
for n in 32 128; do
    ids=()
    for ((i=0; i<n+16; i++)); do ids+=($(((4+17*i)%8191))); done
    for ((r=0; r<8; r++)); do
        for ((j=0; j<6; j++)); do
            m=${modes[$((((r%2==0?j:5-j)+r/2)%6))]}
            export TE_PTX=0 TE_QWEN4_BF16_MIB=0
            if [[ $m == *ptx* ]]; then export TE_PTX=1; fi
            if [[ $m == bf* ]]; then export TE_QWEN4_BF16_MIB=96; fi
            args=()
            if [[ $m == *graph ]]; then args+=(--cuda-replay); fi
            stem=logs/$n-$r-$m
            echo "$stem"
            benchmarks/performance/on-black target/release/examples/qwen4 "$1" "${ids[*]}" \
                --ids --bench "$n" 6 --device cuda --device-mib 512 "${args[@]}" >"$stem.out" 2>"$stem.err"
        done
    done
done
