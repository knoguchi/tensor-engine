# tensor-engine-core

[![crates.io](https://img.shields.io/crates/v/tensor-engine-core.svg)](https://crates.io/crates/tensor-engine-core)
[![docs.rs](https://docs.rs/tensor-engine-core/badge.svg)](https://docs.rs/tensor-engine-core)

Define tensor shapes, validate buffers and infer matrix product types without
running a kernel. This crate has no dependencies.

Read the [Tensor semantics guide](docs/tensor-semantics.md) or open the [crate documentation](https://docs.rs/tensor-engine-core/).

## Types

| Type | Purpose |
|---|---|
| `DType` | what an element is |
| `Encoding` | how the elements are stored |
| `TensorDescriptor` | the element type, the encoding and the shape of one row |
| `BufferView`, `MutableBufferView` | memory that belongs to the caller |
| `TensorBatch` | input: a descriptor, a buffer and a number of rows |
| `TensorBatchOutput` | the same for a result |
| `TensorError` | an error code and a message |

A batch stores dense tensors in row-major order except in the encoding `Q8_0`, which stores columns of blocks.
With `is_constant`, it holds one tensor shared by all rows, such as a weight matrix.

## Element types

| `DType` | Rust type | Use |
|---|---|---|
| `Float32` | `f32` | arithmetic |
| `Float64` | `f64` | arithmetic |
| `UInt32` | `u32` | positions, for `gather` and `top_k_indices` |
| `Int8` | `i8` | also matrices that a `Float32` tensor is multiplied by |
| `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`, `UInt64` | `i16` to `u64` | data such as columns or the channels of an image, for `convert` |

`Encoding` is `Plain`, or `Q8_0` for `Float32` weights in the blocks of GGUF files (experimental).
Blocks of the column codecs `ALP` and `T64` are decoded to plain tensors first. See
[encodings](docs/tensor-semantics.md#encodings) and [column codecs](docs/tensor-semantics.md#column-codecs).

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

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
