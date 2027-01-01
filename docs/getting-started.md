# Getting started

Use Rust 1.92 or later. This guide follows the `develop` branch. For the
published crates, use the API documentation for the version in your project.
You can run the first example on a CPU without model files or GPU libraries.

## Multiply two rows

Clone the repository and run the [CPU example](../tensor-engine-cpu/README.md#example).

```sh
git clone --branch develop https://github.com/knoguchi/tensor-engine.git
cd tensor-engine
cargo test --locked -p tensor-engine-cpu --doc
```

The example checks the output with an assertion. Look for a passing test.
Each row contains a vector of length two. Both rows use the same matrix.

```text
[1 2]   [1 0 1]   [1 2 3]
[3 4] × [0 1 1] = [3 4 7]
```

To use the example in your own Rust project, add the two dependencies
below to your package's `Cargo.toml`. Adjust the paths to your checkout.

```toml
[dependencies]
tensor-engine-core = { path = "../tensor-engine/tensor-engine-core" }
tensor-engine-cpu = { path = "../tensor-engine/tensor-engine-cpu" }
```

Copy the [example](../tensor-engine-cpu/README.md#example) into
`src/main.rs` and run `cargo run`. To print the six values, add
`println!("{result:?}");` before the assertion.

The input descriptor uses shape `[2]` because the batch stores the row
count separately. Set `rows = 2` on both inputs and the output. Set
`is_constant = true` only on the matrix to reuse its six values for
both rows. Allocate space for two output rows of three values each.

## Choose the next step

| Goal | Guide |
| --- | --- |
| Chain a product, bias and softmax | [Rust classifier](../tensor-engine-runtime/README.md#example) |
| Load a model from C or C++ | [Build and link the library](../tensor-engine/README.md#build) |
| Use a GPU and check CPU fallback | [Choose a backend](backends.md) |
| Process database columns in SQL | [ClickHouse integration](clickhouse-integration.md) |
| Keep state between iterations | [Wind tunnel](../examples/lbm/README.md) |

## Build the workspace

From the repository root, build the libraries and open the Rust API reference.

```sh
cargo build --workspace --release --locked
cargo doc --workspace --no-deps --locked --open
```

For C and C++ GPU builds, select the [feature and linker flags](../tensor-engine/docs/c-api.md#select-a-gpu)
for your platform.
