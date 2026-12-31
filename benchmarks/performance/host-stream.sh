#!/usr/bin/env bash
# Run from the workspace root. Each process has an independent RSS peak.
set -euo pipefail
cargo build --locked --release -p tensor-engine-cuda --example host_stream
bench=target/release/examples/host_stream
echo graph,input_mib,mode,host_budget,gpu_budget,trial,ns,read,written,h2d,d2h,host_peak,gpu_peak,rss_peak,tiles
for op in rows sum; do
    for size in 32 256; do
        for trial in 0 1 2; do
            modes=(0 12 96)
            for i in 0 1 2; do
                host=${modes[(trial+i)%3]}
                mode=stream
                if (( host == 0 )); then mode=legacy; fi
                "$bench" "$op" "$size" "$mode" "$host" "$trial"
            done
        done
    done
done
if [[ ${1:-} == --large ]]; then
    for op in rows sum; do
        "$bench" "$op" 33792 stream 96 0
    done
fi
