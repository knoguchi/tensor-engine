#!/bin/bash
# Run from the workspace root. Send CSV to stdout and build logs to stderr.
set -euo pipefail
model=${1:?Pass the Granite 3.1 1B A400M Instruct Q8_0 GGUF path}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
example=target/release/examples/metal_granite
exporter=tensor-engine-llm/examples/granite/export.py
cargo build --release --locked -p tensor-engine-llm --features metal --example metal_granite
uv run --with gguf "$exporter" "$model" "$scratch" --q8
echo 'backend,prompt,prefill_tok_s,decode_tok_s,predictions,weight_upload_bytes,input_bytes,output_bytes,metal_buffer_bytes,dispatches,peak_footprint_bytes'
for engine in cpu metal; do
    for n in 32 128 512 1024; do
        # Keep the F32 expansion outside the measured process and off disk.
        if [[ $engine == cpu ]]; then
            uv run --with gguf "$exporter" "$model" "$scratch" --stdout
        fi | /usr/bin/time -l "$example" "$engine" "$scratch" "$n" >"$scratch/result" 2>"$scratch/time" || {
            cat "$scratch/time" >&2
            exit 1
        }
        peak=$(awk '/peak memory footprint/{print $1}' "$scratch/time")
        echo "$engine,$(cat "$scratch/result"),${peak:?missing peak memory footprint}"
    done
done
