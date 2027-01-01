#!/usr/bin/env bash
# Run from the workspace root on the Mac or on black.
set -eu
unset TE_HALF_TRACE
if [ "$(uname)" = Darwin ]; then
    device=metal
else
    device=cuda
    export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
    export TE_BLACK_CPU=8 TE_PTX=0
fi
out=target/half261/$device
mkdir -p "$out"
cargo test --offline --locked --release -p tensor-engine --features "$device" \
    --test native_half --no-run --message-format=json >"$out/build.jsonl"
bin=$(python3 - "$out/build.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    entries = map(json.loads, f)
    exe, = (r["executable"] for r in entries if r.get("executable")
            and r["target"]["name"] == "native_half")
print(exe)
PY
)
run=("$bin" --ignored --exact measure_native_half --nocapture --test-threads=1)
if [ "$device" = cuda ]; then
    pin=benchmarks/performance/on-black
    "$pin" "${run[@]}" >"$out/time.log"
    TE_HALF_TRACE=1 "$pin" nsys profile --sample=none --cpuctxsw=none \
        --trace=cuda --cuda-memory-usage=true -f true \
        --export=sqlite -o "$out/half" "${run[@]}" >"$out/trace.log"
else
    "${run[@]}" >"$out/time.log"
    TE_HALF_TRACE=1 "${run[@]}" >"$out/trace.log"
fi
python3 benchmarks/stress/native-half/report.py "$out"
