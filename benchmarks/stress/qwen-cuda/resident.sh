#!/bin/bash
# Run in a disposable checkout on black with Wide at ./wide, and the
# baseline, batch-only and fully enabled release binaries in this directory.
set -eu
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
mkdir -p results
for pair in 32:512 33:512 34:512 128:512 512:512 1024:512 128:384 512:400; do
    n=${pair%:*}
    m=${pair#*:}
    ids=()
    for ((i=0;i<n+16;i++)); do ids+=($(((4+17*i)%8191))); done
    for r in {1..4}; do
        order=(base batch both)
        if ((r%2==0)); then order=(both batch base); fi
        for v in "${order[@]}"; do
            stem=results/$n-$m-$r-$v
            benchmarks/performance/on-black ./"$v" wide "${ids[*]}" --ids \
                --bench "$n" 6 --device cuda --device-mib "$m" >"$stem.out" 2>"$stem.err" || {
                    tail "$stem.err" >&2
                    exit 1
                }
        done
    done
    echo "Completed $n tokens with $m MiB"
done
