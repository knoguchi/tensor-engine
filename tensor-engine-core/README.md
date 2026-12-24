# tensor-engine-core

[![crates.io](https://img.shields.io/crates/v/tensor-engine-core.svg)](https://crates.io/crates/tensor-engine-core)
[![docs.rs](https://docs.rs/tensor-engine-core/badge.svg)](https://docs.rs/tensor-engine-core)

The types that the crates of Tensor Engine share: element types, shapes, batches of rows and errors. It has no
dependencies.

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

## Types

| type | what it is |
|---|---|
| `DType` | an element type |
| `TensorDescriptor` | the element type and shape of one row |
| `BufferView`, `MutableBufferView` | memory that belongs to the caller |
| `TensorBatch` | input: a descriptor, a buffer and a number of rows |
| `TensorBatchOutput` | the same for a result |
| `TensorError` | an error code and a message |

A batch holds the tensors of all rows one after another, each in row-major order. With `is_constant`, it holds a
single tensor that all rows share, like the weights of a model.

## Element types

| `DType` | Rust type | use |
|---|---|---|
| `Float32` | `f32` | arithmetic |
| `Float64` | `f64` | arithmetic |
| `UInt32` | `u32` | positions, for `gather` and `top_k_indices` |
| `Int8` | `i8` | matrices that a `Float32` tensor is multiplied by |
| `Q8_0` | `Q8Block` | the same, in the block format of GGUF files; experimental |

## Example

`infer_matmul` returns the type of a product without any data, so a query planner can check the shapes:

```rust
use tensor_engine_core::{DType, TensorDescriptor, TensorError, infer_matmul};

fn main() -> Result<(), TensorError> {
    let features = TensorDescriptor::new(DType::Float32, [3]);
    let weights = TensorDescriptor::new(DType::Float32, [3, 2]);

    let result = infer_matmul(&features, &weights)?;
    assert_eq!(result, TensorDescriptor::new(DType::Float32, [2]));

    // 100 rows of 2 numbers with 4 bytes each.
    assert_eq!(result.byte_size(100)?, 800);

    // The shapes don't match.
    assert!(infer_matmul(&weights, &weights).is_err());
    Ok(())
}
```

To multiply, use [`tensor-engine-cpu`](https://crates.io/crates/tensor-engine-cpu).

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)
