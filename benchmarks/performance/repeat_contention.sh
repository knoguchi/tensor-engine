#!/usr/bin/env bash
# Run from the repository root on the CUDA host with an empty output directory.
set -euo pipefail
out=${1:?output directory required}
mkdir -p "$out"/focus
perf=benchmarks/performance
bin=target/release/examples/concurrent_matmul
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker" > "$out/base.txt"
python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv" >> "$out/base.txt"
cp "$out/base.txt" "$out/pilot.txt"
python3 -B "$perf/contention_calibration.py" "$perf/history/matmul-contention/train.csv.gz" >> "$out/pilot.txt"
cp "$out/base.txt" "$out/control.txt"
vmstat -t 1 > "$out/system.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT

paired_sweep() {
    for i in 1 2 3 4; do
        modes=("$1" "$2")
        if (( i % 2 == 0 )); then modes=("$2" "$1"); fi
        for mode in "${modes[@]}"; do
            "$bin" "$out/$mode.txt" > "$out/$mode$i.csv"
        done
    done
}
paired_sweep base pilot
for i in 1 2 3; do
    "$bin" "$out/base.txt" --train > "$out/train$i.csv"
done
cp "$out/base.txt" "$out/final.txt"
python3 -B "$perf/contention_calibration.py" "$out"/train*.csv >> "$out/final.txt"
paired_sweep control final
for mode in control final; do
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$out/$mode" "$bin" "$out/$mode.txt" --trace > "$out/$mode.log" 2>&1
    grep -E '^(sessions|[1248],)' "$out/$mode.log" > "$out/$mode-trace.csv"
done
i=0
for cycle in 1 2 3 4; do
    for order in 'base pilot final' 'base final pilot' 'pilot base final' \
                 'pilot final base' 'final base pilot' 'final pilot base'; do
        i=$((i+1))
        for mode in $order; do
            "$bin" "$out/$mode.txt" --case=2,2048,2048,20971520 > "$out/focus/$mode$i.csv"
        done
    done
done
python3 -B "$perf/contention_repeat.py" "$out"
python3 -B "$perf/concurrent_matmul.py" "$out"
