#!/bin/bash
set -euo pipefail
# Run from the repository root. Everything goes in a disposable directory.
work=$PWD/${1:-target/metal-profile}
tools=$PWD/benchmarks/granite/metal-profile
brew=/opt/homebrew
if [[ ${2:-} != --rebuild ]]; then
  mkdir "$work"
  curl -fLsS https://github.com/ggml-org/ggml/archive/refs/tags/v1.3.0.tar.gz -o "$work/ggml.tar.gz"
  echo "23607509b44d9a6ced6f0ebfbc19505c014a47395e8edd1082b1a9fc61322832  $work/ggml.tar.gz" | shasum -a256 -c -
  tar -xzf "$work/ggml.tar.gz" -C "$work"
  mkdir "$work/te"
  git archive HEAD Cargo.toml Cargo.lock README.md LICENSE tensor-engine tensor-engine-* | tar -x -C "$work/te"
  cp benchmarks/granite/llama.cpp "$work/"
  python3 "$tools/instrument.py" "$work"
fi
cd "$work"
clang -fobjc-arc -O3 -dynamiclib -framework Foundation -framework Metal "$tools/counters.m" -o "$work/libtrace.dylib"
cmake -S ggml-1.3.0 -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DGGML_BACKEND_DL=ON \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DCMAKE_MODULE_LINKER_FLAGS="$work/libtrace.dylib"
cmake --build build --target ggml-metal -j 6
mkdir -p plugins
cp build/bin/libggml-metal.so plugins/
cp "$brew"/opt/ggml/libexec/libggml-{blas,cpu-apple_m4}.so plugins/
c++ -O3 -std=c++17 -I"$brew/include" llama.cpp -L"$brew/lib" -lllama -lggml -lggml-base "$work/libtrace.dylib" -o llama
cd te
RUSTFLAGS="-C link-arg=$work/libtrace.dylib" cargo build --release --locked -p tensor-engine-llm --features metal --example metal_granite
