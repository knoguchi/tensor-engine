# Getting started

Start with a CPU product. You need Git and Rust 1.92 or later. Run the
following commands from a terminal. No model files or GPU are required.

```bash
git clone --branch develop https://github.com/knoguchi/tensor-engine.git
cd tensor-engine
cargo test --locked -p tensor-engine-cpu --doc
```

## Check the result

The [CPU example](../tensor-engine-cpu/README.md#example) multiplies two
rows by one shared matrix. Each output row contains the two input values
followed by their sum.

| Input row | Output row |
| --- | --- |
| `[1, 2]` | `[1, 2, 3]` |
| `[3, 4]` | `[3, 4, 7]` |

The example checks all six values with an assertion. Look for a passing
test result in the terminal. Change the weights in the example and rerun
the command to check your prediction.

## Run a graph

The [Rust classifier](../tensor-engine-runtime/README.md#example) adds
a bias and converts scores to probabilities. Run its examples with
`cargo test --locked -p tensor-engine-runtime --doc`. Follow the same
batch through the [architecture](architecture.md) or use the
[C and C++ interface](../tensor-engine/README.md).

## Build the workspace

```bash
cargo build --workspace --release --locked
cargo test --workspace --locked
cargo doc --workspace --no-deps --locked --open
```

On macOS the workspace tests exercise Metal. See [Choosing a backend](backends.md)
for platform requirements and the [ROCm guide](../tensor-engine-rocm/README.md)
for AMD GPU tests.
To test the C ABI and compile the C examples, use a C and C++ toolchain
with AddressSanitizer and UndefinedBehaviorSanitizer.

```bash
CC=clang CXX=clang++ bash tensor-engine/tests/c/run.sh
```
