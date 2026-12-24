# Tensor Engine

[![Build](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml/badge.svg?branch=develop)](https://github.com/knoguchi/tensor-engine/actions/workflows/build.yml)

A database-independent tensor library in Rust. It runs tensor operations over
batches of rows, so that a database can evaluate them inside a SQL query. The
first target is machine-learning inference in ClickHouse:

```sql
SELECT id, matmul(features, weights) AS prediction
FROM inference_data;
```

The ClickHouse integration is developed separately. This repository contains
the engine and its C ABI.

## Status

Early development; the API may change. Currently implemented:

- `matmul` for `[n] × [n, m]` and `[k, n] × [n, m]`
- graphs of generic operators, enough for a complete language model
  ([Rust](tensor-engine-runtime/examples/granite/main.rs) and
  [C](tensor-engine/examples/granite.c) examples)
- `Float32` and `Float64`, `UInt32` for indices, and `Int8` and `Q8_0` for
  the matrices of a model
- per-row and constant (shared) inputs
- a single-threaded CPU backend

## Crates

| Crate | Purpose |
|-------|---------|
| [`tensor-engine-core`](tensor-engine-core/README.md) | Data types, descriptors, batches, and the `matmul` contract |
| [`tensor-engine-ir`](tensor-engine-ir/README.md) | Typed computation graph with shape resolution |
| [`tensor-engine-cpu`](tensor-engine-cpu/README.md) | CPU implementation of the operations |
| [`tensor-engine-runtime`](tensor-engine-runtime/README.md) | Graph execution |
| [`tensor-engine`](tensor-engine/README.md) | C ABI, built as the static library `libtensor_engine.a` |

## Build

Requires Rust 1.92 or later.

```bash
cargo build --workspace --release
cargo test --workspace
```

`tensor-engine/tests/c/run.sh` tests the C ABI from C and C++.

## Usage

### Rust

Two rows of features multiplied by one shared weight matrix:

```rust
use tensor_engine_cpu::matmul;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};

fn main() -> Result<(), TensorError> {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let mut prediction = [0.0f32; 6];

    matmul(
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2]),
            data: BufferView::from_slice(&features),
            rows: 2,
            is_constant: false,
        },
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
            data: BufferView::from_slice(&weights),
            rows: 2,
            is_constant: true,
        },
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [3]),
            data: MutableBufferView::from_slice(&mut prediction),
            rows: 2,
        },
    )?;

    assert_eq!(prediction, [1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
    Ok(())
}
```

### C

Call `te_matmul_resolve` to get the output type and size, allocate the output,
then call `te_matmul`. `te_model_load` and the functions after it do the same for
a whole graph. See
[`tensor_engine.h`](tensor-engine/include/tensor_engine.h).

## Documentation

- [Architecture](docs/tensor_engine_tensor_sql_architecture_v0.1.md)
- [Core semantics and C ABI](docs/tensor_core_semantics_specification_v0.1.md)
- [Tensor IR](docs/TENSOR_IR_SPEC.md)
- [ClickHouse `Tensor` type](docs/CLICKHOUSE_TENSOR_TYPE_SPEC.md) (Japanese)

## License

[Apache License 2.0](LICENSE)
