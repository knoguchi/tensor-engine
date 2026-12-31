#!/usr/bin/env bash
# Run from the workspace root on Linux with CUDA, cuBLAS and Nsight Systems.
set -euo pipefail
out=${1:?Specify a fresh output directory}
mkdir "$out"
cargo build --release --locked -p tensor-engine-cuda --example stream_weights --example k_calibration
probe=target/release/examples/k_calibration
bin=target/release/examples/stream_weights
base=benchmarks/performance/history/k-panel-cost/calibration.csv
"$probe" --allocation > "$out/allocation.csv"
"$probe" --pair > "$out/pair.csv"

for group in solo pair legacy; do
    args=(--pressure "--auto=$base")
    if [[ $group != solo ]]; then args+=(--pair); fi
    if [[ $group != legacy ]]; then
        args+=("--allocation=$out/allocation.csv" "--contended=$out/pair.csv")
    fi
    for size in small large; do
        if [[ $size == large ]]; then
            if (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) < 22000000 )); then
                echo "Insufficient available RAM for the oversized matrix" >&2
                exit 1
            fi
            args+=(--large)
        fi
        f="$out/$size-$group"
        nice -n 10 "$bin" "${args[@]}" > "$f.csv"
        nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite -o "$f" \
            "$bin" "${args[@]}" --trace > "$f.log" 2>&1
        grep -E '^(m,k,|[0-9]+,)' "$f.log" > "$f-trace.csv"
    done
done
python3 -B benchmarks/performance/k_pressure.py "$out"
