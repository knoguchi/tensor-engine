#!/usr/bin/env bash
# Run from the repository root on the CUDA host.
set -euo pipefail
out=${1:?empty output directory required}
mkdir -p "$out"
perf=benchmarks/performance
h=$perf/history/mixed-matmul
bin=target/release/examples/concurrent_matmul
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker" > "$out/fair.txt"
python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv" >> "$out/fair.txt"
python3 -B "$perf/contention_calibration.py" "$perf"/history/matmul-contention/repeat/train*.csv.gz >> "$out/fair.txt"
python3 -B "$perf/mixed_calibration.py" "$h"/train*.csv.gz |
    python3 -B "$perf/mixed_validation.py" "$h" |
    python3 -B "$perf/fair_calibration.py" >> "$out/fair.txt"
for i in 1 2 3 4; do
    "$bin" "$out/fair.txt" --mixed > "$out/fair$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/fair" "$bin" "$out/fair.txt" --mixed --trace > "$out/fair.log" 2>&1
grep -E '^(sessions|[1248],)' "$out/fair.log" > "$out/fair-trace.csv"
python3 -B "$perf/fair_matmul.py" "$out"
