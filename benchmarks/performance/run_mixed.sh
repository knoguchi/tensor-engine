#!/usr/bin/env bash
# Run from the repository root on black.
set -euo pipefail
out=${1:?empty output directory required}
perf=benchmarks/performance
bin=target/release/examples/concurrent_matmul
mkdir -p "$out/evaluation"
cargo build --locked --release -p tensor-engine-cuda --example concurrent_matmul
python3 -B "$perf/share_calibration.py" "$perf/history/reused-worker" > "$out/base.txt"
python3 -B "$perf/setup_calibration.py" "$perf/history/matmul-setup/setup.csv" >> "$out/base.txt"
python3 -B "$perf/contention_calibration.py" "$perf"/history/matmul-contention/repeat/train*.csv.gz >> "$out/base.txt"
for i in 1 2 3; do
    "$bin" "$out/base.txt" --mixed --train > "$out/train$i.csv"
done
sweep() {
    for i in 1 2 3 4; do
        modes=(base mixed)
        if (( i % 2 == 0 )); then modes=(mixed base); fi
        for mode in "${modes[@]}"; do
            "$bin" "$1/$mode.txt" --mixed > "$1/$mode$i.csv"
        done
    done
}
cp "$out/base.txt" "$out/mixed.txt"
python3 -B "$perf/mixed_calibration.py" "$out"/train*.csv >> "$out/mixed.txt"
sweep "$out"
eval_dir="$out/evaluation"
cp "$out/base.txt" "$eval_dir/base.txt"
cp "$out/base.txt" "$eval_dir/mixed.txt"
python3 -B "$perf/mixed_calibration.py" "$out"/train*.csv |
    python3 -B "$perf/mixed_validation.py" "$out" >> "$eval_dir/mixed.txt"
sweep "$eval_dir"
for mode in base mixed; do
    nsys profile -t cuda --sample=none --cpuctxsw=none --export=sqlite \
        -o "$eval_dir/$mode" "$bin" "$eval_dir/$mode.txt" --mixed --trace > "$eval_dir/$mode.log" 2>&1
    grep -E '^(sessions|[1248],)' "$eval_dir/$mode.log" > "$eval_dir/$mode-trace.csv"
done
python3 -B "$perf/mixed_matmul.py" "$eval_dir"
