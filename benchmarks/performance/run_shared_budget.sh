#!/usr/bin/env bash
# Run from the repository root with the archived #133 calibration.
set -euo pipefail
out=${1:?empty output directory required}
mkdir -p "$out"
perf=benchmarks/performance
h=$perf/history/mixed-matmul
bin=target/release/examples/concurrent_matmul
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
{
    python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker"
    python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv"
    python3 -B "$perf/contention_calibration.py" "$perf"/history/matmul-contention/repeat/train*.csv.gz
    python3 -B "$perf/mixed_calibration.py" "$h"/train*.csv.gz |
        python3 -B "$perf/mixed_validation.py" "$h"
} > "$out/model.txt"
for i in 1 2 3 4; do
    "$bin" "$out/model.txt" --mixed --pool=1 > "$out/full$i.csv"
    "$bin" "$out/model.txt" --mixed --pool=2 > "$out/limited$i.csv"
done
for mode in full limited; do
    d=1
    if [[ $mode == limited ]]; then d=2; fi
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$out/$mode" "$bin" "$out/model.txt" --mixed --pool="$d" --trace > "$out/$mode.log" 2>&1
    grep -E '^(sessions|[1248],)' "$out/$mode.log" > "$out/$mode-trace.csv"
done
python3 -B "$perf/shared_budget.py" "$out"
