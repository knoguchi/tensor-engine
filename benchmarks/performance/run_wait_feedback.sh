#!/usr/bin/env bash
# Run from the repository root on a CUDA host.
set -euo pipefail
out=${1:?empty output directory required}
mkdir -p "$out"
perf=benchmarks/performance
h=$perf/history/mixed-matmul
bin=target/release/examples/concurrent_matmul
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker" > "$out/feedback.txt"
python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv" >> "$out/feedback.txt"
python3 -B "$perf/contention_calibration.py" "$perf"/history/matmul-contention/repeat/train*.csv.gz >> "$out/feedback.txt"
python3 -B "$perf/mixed_calibration.py" "$h"/train*.csv.gz |
    python3 -B "$perf/mixed_validation.py" "$h" >> "$out/feedback.txt"
for i in 1 2 3 4; do
    "$bin" "$out/feedback.txt" --mixed --feedback > "$out/feedback$i.csv"
done
nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
    -o "$out/feedback" "$bin" "$out/feedback.txt" --mixed --feedback --trace > "$out/feedback.log" 2>&1
grep -E '^(sessions|[1248],)' "$out/feedback.log" > "$out/feedback-trace.csv"
python3 -B "$perf/wait_feedback.py" "$out"
