#!/usr/bin/env bash
set -euo pipefail
export CLICKHOUSE_WATCHDOG_ENABLE=0 TE_LOCK_TRACE=$PWD/locks.csv
touch locks.csv
mkdir data
sed -e 's/enable_tensor_engine_gpu/enable_tensor_gpu/g' -e 's/allow_experimental_tensor_type/allow_experimental_fixed_array_type/g' benchmarks/performance/clickhouse/server.xml >server.xml
if ss -H -ltn "sport = :18180" | grep -q .; then exit 1; fi
taskset -c 0-15 ./clickhouse server --config-file="$PWD/server.xml" >server.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..60}; do
    kill -0 "$pid"
    if curl -fsS http://127.0.0.1:18180/ping 2>/dev/null; then break; fi
    sleep 1
done
kill -0 "$pid"
taskset -c 0-15 python3 -B benchmarks/performance/concurrent-api/setup.py
taskset -c 0-15 python3 -B benchmarks/performance/concurrent-api/run.py "$pid" "$@"
