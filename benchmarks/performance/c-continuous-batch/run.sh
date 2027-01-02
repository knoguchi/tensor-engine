#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
d=benchmarks/performance/c-continuous-batch
out=$(realpath -m "${1:?output directory}")
model="$PWD/model"
mkdir -p "$out"
target="${CARGO_TARGET_DIR:-$PWD/target}"
pin=$(cat /sys/devices/cpu_core/cpus)

python3 - "$out/workload.txt" <<'PY'
from pathlib import Path
from sys import argv

ids = Path("benchmarks/granite/tokens.txt").read_text().split()
assert len(ids) >= 143
with Path(argv[1]).open("w") as stream:
    for i in range(16):
        length = (17, 65, 128, 31)[i % 4]
        tokens = (16, 32, 8, 24)[i % 4]
        print(length, tokens, *ids[i:i+length], file=stream)
PY

cargo build --release --locked -p tensor-engine-llm --features c-api --lib --example continuous_batch
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror \
  -Itensor-engine-llm/include "$d/client.c" "$target/release/libtensor_engine_llm.a" \
  -lpthread -ldl -lm -o "$out/client"
taskset --cpu-list "$pin" "$target/release/examples/continuous_batch" "$out/workload.txt" >"$out/rust.csv"
taskset --cpu-list "$pin" "$out/client" "$model/model.txt" "$model/weights.bin" "$out/workload.txt" >"$out/c.csv"
