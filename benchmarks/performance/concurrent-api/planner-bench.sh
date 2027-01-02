#!/usr/bin/env bash
set -euo pipefail
d=benchmarks/performance/concurrent-api
root=$PWD
table=$root/$d/black.costs
run() (
    local mode=$1 design=$2 path=$3
    shift 3
    mkdir -p "$path"
    cd "$path"
    ln -s "$root/benchmarks" benchmarks
    ln -s "$root/client.so" client.so
    ln -s "$root/clickhouse" clickhouse
    unset TE_C_ABI_COSTS TE_BENCH_SMALL TE_BENCH_ROWS
    if [[ $mode == calibrated ]]; then export TE_C_ABI_COSTS=$table; fi
    if [[ $design == tiny ]]; then export TE_BENCH_SMALL=1 TE_BENCH_ROWS=1; fi
    export TE_LOCK_TRACE=$PWD/locks.csv
    touch locks.csv locks.placement
    taskset -c 0-15 python3 -B "$d/run.py" c c "$@"
    if [[ ${C_ONLY:-0} == 0 ]]; then bash "$d/server.sh" ch "$@"; fi
)
run calibrated dense dense 6
for round in 0 1; do
    order=(control calibrated)
    if ((round % 2)); then order=(calibrated control); fi
    for mode in "${order[@]}"; do
        run "$mode" dense "paired/$round-$mode" 6 2
    done
done
for mode in control calibrated; do
    run "$mode" tiny "tiny/$mode" 6 1 2 4
done
