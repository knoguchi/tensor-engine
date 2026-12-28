#!/usr/bin/env bash
# Launch from a fresh scratch directory. Set M to the GGUF and B to the llama.cpp build.
set -euo pipefail
: "${M:?set M to the absolute GGUF path}" "${B:?set B to the absolute llama.cpp build path}"
export M B
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
backends=(engine llama)
extract_args=()
report_args=()
if [[ ${ENGINE_ONLY:-0} == 1 ]]; then
    backends=(engine)
    extract_args=(--engine-only)
    report_args=(--baseline "${BASELINE:-$repo/benchmarks/performance/history/granite-pr19}")
    REVISION=${REVISION:-$(git -C "$repo" rev-parse HEAD)}
fi
git clone --quiet --no-hardlinks "$repo" work
git -C work checkout -q --detach "${REVISION:-ee0e6b2888d2f32fe2ba48d807984f9ac0be5216}"
cp "$here"/{ranges.cpp,instrument.py} .
bash "$here/build.sh"
python3 work/tensor-engine-llm/examples/granite/export.py "$M" packed --q8
for backend in "${backends[@]}"; do
    bash "$here/capture.sh" "$backend" timeline >"$backend-time.log" 2>&1
done
for CACHE in none all; do
    export CACHE
    for phase in prefill decode64; do
        for backend in "${backends[@]}"; do
            name=$backend-$phase-$CACHE
            bash "$here/capture.sh" "$backend" "$phase" >"$name.log" 2>&1
            ncu -i "$name.ncu-rep" --csv --page raw --print-units base >"$name.csv"
        done
    done
done
python3 "$here/extract.py" . export "${extract_args[@]}"
python3 "$here/report.py" export --counters all "${report_args[@]}"
