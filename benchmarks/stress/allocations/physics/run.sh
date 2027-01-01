#!/usr/bin/env bash
# Run with the release CUDA library from the chosen revision.
set -euo pipefail
dest=${1:?expected output directory}
mkdir -p "$dest"
dir=benchmarks/stress/allocations/physics
base=benchmarks/stress/replay/physics
cuda=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH="$cuda/lib64:${LD_LIBRARY_PATH:-}"
cc -O2 -shared -fPIC -I"$cuda/include" "$dir/observe.c" -L"$cuda/lib64" -lcupti -o target/observer.so
"$base/run.sh" direct >"$dest/direct.log"
cp -r target/physics-replay/direct "$dest/"
TE_CUDA_REGION_REPLAY=0 python3 "$dir/measure.py" probe >"$dest/allocations.csv"
TE_CUDA_REGION_REPLAY=0 python3 "$dir/measure.py" peak >"$dest/peak.csv"
