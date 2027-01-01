#!/bin/bash
# Run with the release binary ./opt and the pinned fixture ./wide on black.
set -eu
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
mkdir fast
for n in 128 32 512 1024 34 33; do
    ids=()
    for ((i=0;i<n+16;i++)); do ids+=($(((4+17*i)%8191))); done
    rounds=2
    if ((n==128)); then rounds=8; fi
    for ((r=1;r<=rounds;r++)); do
        order=(0 96)
        if (( r%2==0 )); then order=(96 0); fi
        for mib in "${order[@]}"; do
            stem=fast/$n-$mib-$r
            TE_QWEN4_BF16_MIB=$mib benchmarks/performance/on-black ./opt wide "${ids[*]}" \
                --ids --bench "$n" 6 --device cuda --device-mib 512 >"$stem.out" 2>"$stem.err" || {
                    tail "$stem.err" >&2
                    exit 1
                }
        done
    done
    echo "Completed $n"
done
