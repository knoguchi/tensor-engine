#!/usr/bin/env bash
# Run from the workspace root on the Mac or on black.
set -eu
if [ "$(uname)" = Darwin ]; then
    device=metal
else
    device=cuda
    export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
    export TE_BLACK_CPU=8 TE_PTX=0
fi
out=target/observe262/$device
mkdir -p "$out"
cargo test --offline --locked --release -p tensor-engine --features "$device" \
    --test async_observation --no-run --message-format=json >"$out/build.jsonl"
bin=$(python3 - "$out/build.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    entries = map(json.loads, f)
    exe, = (r["executable"] for r in entries if r.get("executable")
            and r["target"]["name"] == "async_observation")
print(exe)
PY
)
run=("$bin" --ignored --exact measure_observations --nocapture --test-threads=1)
if [ "$device" = cuda ]; then
    pin=benchmarks/performance/on-black
    "$pin" "${run[@]}" >"$out/time.log"
else
    "${run[@]}" >"$out/time.log"
fi
python3 benchmarks/stress/async-observation/report.py "$out"
