#!/usr/bin/env bash
# Run from a new private work directory. B is the ClickHouse Ninja build.
set -euo pipefail
: "${B:?ClickHouse build_gpu}" "${TE:?Tensor Engine checkout with both PRs}"
bench=$(cd "$(dirname "$0")" && pwd)
for f in before after; do
    mkdir "$f"
    git -C "$TE" archive 330e5a0a3b11fd72105a05fc314957f28ee229ce | tar xf - -C "$f"
done
# The builds use the same #88 memory ABI required by the ClickHouse objects.
# Discard the separate charge for input staging in the direct-path build.
# This comparison only uses host I/O via tensorGraphEvaluate.
sed -i '/let mut held = hold(Space::Device, 0);/d; /held.resize(held.bytes() + count \* row);/d; /use tensor_engine_core::memory::{Space, hold};/d' after/tensor-engine/src/gpu.rs
git -C "$TE" diff 2f1dd45 1ceaf54 -- tensor-engine/src/gpu.rs tensor-engine-cuda/src |
    (cd after && git apply -)
ninja -C "$B" -t commands programs/clickhouse | tail -1 >link
cp "$bench"/{probe.c,run.py,server.py,paired.py,link.py,activity.c,traffic.py} .
gcc -shared -O2 -fPIC -I/usr/local/cuda/include activity.c -L/usr/local/cuda/lib64 -lcupti -o activity.so
for variant in before after; do
    (cd "$variant" && cargo build --release --locked -p tensor-engine --features cuda)
    python3 link.py "$variant"
done
