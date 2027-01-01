#!/bin/bash
# From the repository root on black. Supply the Wide and saved output directories.
set -euo pipefail
wide=$(realpath "${1:?Wide directory}")
saved=$(realpath "${2:?directory with saved new- and llama-*.out}")
dest=$(mktemp -d /tmp/te-profile.XXXXXX)
echo "$dest"
dir=benchmarks/stress/qwen-cuda
cp "$dir"/*.sh "$dir"/*.py "$dir"/inputs.sha256 "$dest"
ln -s "$wide" "$dest/wide"
cp "$saved"/{llama,new}-*.out "$dest"
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
extract() { git archive "$1" | tar xf - -C "$dest"; }
extract 4a75e5f
(
    cd "$dest"
    sha256sum -c inputs.sha256
    cargo build --locked --release -p tensor-engine-llm --features cuda,qwen4 --example qwen4
    cp target/release/examples/qwen4 plain
    for n in 32 128; do
        ids=()
        for ((i=0;i<n+16;i++)); do ids+=($(((4+17*i)%8191))); done
        for ((r=1;r<=n/16;r++)); do
            benchmarks/performance/on-black ./plain wide "${ids[*]}" --ids --bench "$n" 6 \
                --device cuda --device-mib 512 >"plain-$n-$r.out"
        done
    done
    bash build.sh
    bash capture.sh
)
extract 4a75e5f
(cd "$dest"; bash controls.sh; bash build.sh; bash alt.sh)
extract 7b8d2a1
cd "$dest"
bash build.sh
sed -e '/^GGML_CUDA/d' -e 's/single128/prev128/g' alt.sh >previous.sh
bash previous.sh
python3 analyze.py .
