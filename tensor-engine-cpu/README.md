# tensor-engine-cpu

[![crates.io](https://img.shields.io/crates/v/tensor-engine-cpu.svg)](https://crates.io/crates/tensor-engine-cpu)
[![docs.rs](https://docs.rs/tensor-engine-cpu/badge.svg)](https://docs.rs/tensor-engine-cpu)

Multiply a batch of vectors or matrices on one CPU thread. The kernel reads
borrowed inputs and writes into memory allocated by the caller.

Read the [CPU execution guide](docs/cpu-execution.md) or open the [crate documentation](https://docs.rs/tensor-engine-cpu/).

## Example

Multiply two rows by a shared 2 × 3 matrix. The output holds three values per row.

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cpu::matmul;

fn main() -> Result<(), TensorError> {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let mut result = [0.0f32; 6];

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
            is_constant: true, // one matrix for all rows
        },
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [3]),
            data: MutableBufferView::from_slice(&mut result),
            rows: 2,
        },
    )?;

    assert_eq!(result, [1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
    Ok(())
}
```

## Matrix multiplication

| Left | Right | Result |
|---|---|---|
| `Float32` | `Float32`, `Int8` or `Q8_0` | `Float32` |
| `Float64` | `Float64` | `Float64` |
| Any integer | Same integer | Same integer |

With an 8-bit matrix, `matmul` rounds the left operand to 8 bits too, with a scale for every 32 elements, and multiplies
integers. `ops::matmul_converted` multiplies by the elements of an `Int8` matrix as `Float32`, and rounds nothing to 8
bits.

`matmul` detects the instructions of the CPU at run time and uses the best ones. Each call uses one thread.

| Architecture | Floating point | 8-bit matrices |
|---|---|---|
| x86-64 | AVX-512, or AVX2 with FMA | AVX-512 VNNI, AVX-VNNI, or AVX2 with FMA and F16C |
| ARM64 | NEON | NEON with dot products |

Other CPUs use portable Rust.

## Other operators

The module `ops` has the rest: `add`, `mul`, `max`, `min`, `less`, `equal`, `keep`, `exp`, `sqrt`, `reciprocal`, `abs`, `softmax`,
`reduce_sum`, `reduce_max`, `reduce_min`, `reduce_prod`, `cumulative_sum`, `cumulative_max`, `cumulative_min`, `concat`, `slice`,
`transpose`, `gather`, `top_k_values`, `top_k_indices`, `contains`, `convert`, `dequantize`, and `matmul_nd` for tensors with more
dimensions. [`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir) describes what they compute, and
[`tensor-engine-runtime`](https://crates.io/crates/tensor-engine-runtime) runs whole graphs of them.

## Encoded columns

`codec::decode` decodes a block of the ClickHouse codecs `ALP`, for floats, and
`T64`, for integers, in all their variants. See [column codecs](https://knoguchi.github.io/tensor-engine/tensor-engine-core/docs/tensor-semantics.html#column-codecs).

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
