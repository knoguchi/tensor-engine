#!/usr/bin/env bash
set -euo pipefail
d=benchmarks/performance/concurrent-api
root=$PWD
results=$(realpath -m "${RESULTS:-strategy-results}")
mkdir -p "$results"

run() (
    case=$1 mode=$2 target=$3
    shift 3
    path=$results/$case/$mode/$target
    mkdir -p "$path"
    cd "$path"
    ln -s "$root/benchmarks" benchmarks
    ln -s "$root/client.so" client.so
    ln -s "$root/clickhouse" clickhouse
    unset TE_PLAN_PROBE TE_C_ABI_WORK_BYTES TE_BENCH_EXPRESSION TE_BENCH_SMALL TE_BENCH_ROWS TE_CUDA_REGION_REPLAY
    export TE_C_ABI_COSTS=$root/$d/black.costs TE_LOCK_TRACE=$PWD/locks.csv
    case "$case" in
        tight) export TE_C_ABI_WORK_BYTES=393216 TE_BENCH_SMALL=1 ;;
        expression) export TE_BENCH_EXPRESSION=1 ;;
        replay) export TE_BENCH_EXPRESSION=tensor ;;
    esac
    if [[ $mode == auto ]]; then
        export TE_C_ABI_COSTS=$results/calibration/profile.costs
    else
        export TE_PLAN_PROBE=$mode
    fi
    touch locks.csv locks.placement
    if [[ $target == c ]]; then
        taskset -c 0-15 python3 -B "$d/run.py" c requests "$@"
    else
        bash "$d/server.sh" requests "$@"
    fi
)

case "$1" in
    calibrate)
        results=$results/calibration
        mkdir -p "$results"
        for mode in whole,fused,direct tile,fused,direct stream,fused,direct; do
            run tight "$mode" c 3 2
        done
        for case in expression replay; do
            for mode in whole,fused,direct whole,separate,direct whole,fused,replay whole,separate,replay; do
                run "$case" "$mode" c 3 2
            done
        done
        python3 "$d/strategy-results.py" profile "$results" "$d/black.costs" >"$results/profile.costs"
        ;;
    compare)
        for target in c ch; do
            run dense auto "$target" 6 1 2
            for case in tight expression replay; do
                run "$case" whole,fused,direct "$target" 3 2
                run "$case" auto "$target" 3 2
            done
        done
        python3 "$d/strategy-results.py" compare "$results" >"$results/summary.csv"
        ;;
esac
