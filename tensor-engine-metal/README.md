# tensor-engine-metal

[![crates.io](https://img.shields.io/crates/v/tensor-engine-metal.svg)](https://crates.io/crates/tensor-engine-metal)
[![docs.rs](https://docs.rs/tensor-engine-metal/badge.svg)](https://docs.rs/tensor-engine-metal)

Multiply batches of vectors and matrices on the GPU with Metal: `Float32`, `Int8` or `Q8_0` weights. Only macOS
has this backend. On other systems the crate compiles to nothing.

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

Read the [crate documentation](https://docs.rs/tensor-engine-metal/) for the API.

## Example

Upload a constant weight matrix once, then multiply rows of features by it:

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_metal::Device;

fn main() -> Result<(), TensorError> {
    let features = [1.0f32, 2.0, 3.0, 4.0];
    let weights = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let mut result = [0.0f32; 6];

    let device = Device::new()?;
    let matrix = device.upload(&TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
        data: BufferView::from_slice(&weights),
        rows: 2,
        is_constant: true,
    })?;
    device.matmul(
        &TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2]),
            data: BufferView::from_slice(&features),
            rows: 2,
            is_constant: false,
        },
        &matrix,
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

## Behavior

- The weight matrix stays in device memory until the `DeviceMatrix` is dropped.
  Each call copies the left operand to the device, waits for the GPU and copies the result back.
- Results match `tensor_engine_cpu::matmul` up to the rounding error of the sum. The GPU may
  combine operations differently, so the results are not bit-identical.
- Supported operands: `Float32` times `Float32`, `Int8` or `Q8_0`. Apple GPUs have no double precision,
  so `Float64` is not supported. Other operators run on the CPU.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)

## Graph execution

Pass a mutable `Device` and a byte budget to `tensor_engine_runtime::execute_on`.
Supported dense Float32 operations include vector or matrix products with a
constant right matrix, scalar constants, Add, Mul, Exp, Sqrt and Reciprocal.
Elementwise inputs may repeat a contiguous suffix of the output shape,
including a scalar or bias vector. Unsupported layouts run on the CPU.
The graph path uses separate per-call buffers and waits for each operation.
Intermediate results stay on the device until a host reader or eviction needs them.

Run the hardware comparison from the workspace root with
`cargo test --locked -p tensor-engine --test gpu_graph`.
