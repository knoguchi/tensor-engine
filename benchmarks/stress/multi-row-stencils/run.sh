#!/usr/bin/env bash
# Run from the workspace root on black.
set -eu
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TE_BLACK_CPU=8 TE_PTX=0
unset TE_STENCIL_TRACE
out=target/stencil259
mkdir -p "$out"
cargo test --offline --locked --release -p tensor-engine --features cuda \
    --test multi_row_stencil --no-run --message-format=json >"$out/build.jsonl"
bin=$(python3 - "$out/build.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    entries = map(json.loads, f)
    exe, = (r["executable"] for r in entries if r.get("executable")
            and r["target"]["name"] == "multi_row_stencil")
print(exe)
PY
)
run=("$bin" --ignored --exact measure_multi_row_stencils --nocapture --test-threads=1)
pin=benchmarks/performance/on-black
"$pin" "${run[@]}" >"$out/time.log"
TE_STENCIL_TRACE=1 "$pin" nsys profile --sample=none --cpuctxsw=none \
    --trace=cuda --cuda-graph-trace=node --cuda-memory-usage=true -f true \
    --export=sqlite -o "$out/stencil" "${run[@]}" >"$out/trace.log"
python3 benchmarks/stress/multi-row-stencils/report.py "$out"
