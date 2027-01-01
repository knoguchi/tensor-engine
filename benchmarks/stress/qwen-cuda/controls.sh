set -eu
export LD_LIBRARY_PATH=$HOME/p/llama.cpp/build-cuda13/bin:/usr/local/cuda/lib64
test ! -e .git
sed -i 's/for chunk in ids.chunks(32)/for chunk in ids.chunks(ids.len())/' tensor-engine-llm/src/qwen4/resident/mod.rs
cargo build --offline --locked --release -p tensor-engine-llm --features cuda,qwen4 --example qwen4 >single.log 2>&1
cp target/release/examples/qwen4 single
L=$HOME/p/llama.cpp
g++ -O3 -std=c++17 -I$L/include -I$L/ggml/include benchmarks/granite/llama.cpp -L$L/build-cuda13/bin -Wl,-rpath-link,$L/build-cuda13/bin -lllama -lggml -lggml-base -ldl -o native
ids=()
for ((i=0;i<144;i++)); do ids+=($(((4+17*i)%8191))); done
pin=benchmarks/performance/on-black
for r in {1..8}; do
  order=(single plain native eager)
  if ((r%2==0)); then order=(eager native plain single); fi
  for v in "${order[@]}"; do
    case $v in
      single|plain) "$pin" ./"$v" wide "${ids[*]}" --ids --bench 128 6 --device cuda --device-mib 512 ;;
      native) "$pin" ./native wide/reference.gguf cuda-native 6 128 "${ids[@]}" ;;
      eager) GGML_CUDA_DISABLE_GRAPHS=1 "$pin" ./native wide/reference.gguf cuda-native 6 128 "${ids[@]}" ;;
    esac >"test-$v-$r.out" 2>"test-$v-$r.err"
  done
done
