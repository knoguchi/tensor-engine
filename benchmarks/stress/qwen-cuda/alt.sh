set -eu
source <(sed '/^for n in/,$d' capture.sh)
ids=()
for ((i=0;i<144;i++)); do ids+=($(((4+17*i)%8191))); done
GGML_CUDA_DISABLE_GRAPHS=1 trace eager128 ./llama wide/reference.gguf cuda-native 2 128 "${ids[@]}"
trace single128 ./target/release/examples/qwen4 wide "${ids[*]}" --ids --bench 128 3 --device cuda --device-mib 512
