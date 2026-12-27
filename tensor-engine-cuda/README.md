# tensor-engine-cuda

[![crates.io](https://img.shields.io/crates/v/tensor-engine-cuda.svg)](https://crates.io/crates/tensor-engine-cuda)
[![docs.rs](https://docs.rs/tensor-engine-cuda/badge.svg)](https://docs.rs/tensor-engine-cuda)

Multiply batches of `Float32` vectors and matrices on an NVIDIA GPU with CUDA. Only Linux
has this backend. On other systems the crate compiles to nothing.

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

Read the [crate documentation](https://docs.rs/tensor-engine-cuda/) for the API.

## Example

Upload a constant weight matrix once, then multiply rows of features by it:

```rust,no_run
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cuda::Device;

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

- The CUDA driver is loaded when `Device::new` runs. Building the crate needs nvcc from the CUDA toolkit: `build.rs`
  compiles `kernels/matmul.cu` to PTX, which the driver compiles for the device. Set `NVCC` when nvcc is not in `PATH`
  or in `/usr/local/cuda/bin`. `Device::new` fails with `Internal` when no driver or GPU is present.
- The weight matrix stays in device memory until the `DeviceMatrix` is dropped. Each call copies the left
  operand to the device, waits for the stream and copies the result back.
- Results match `tensor_engine_cpu::matmul` up to the rounding error of the sum.
- Only `Float32` is supported. Other operators run on the CPU.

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
`cargo test --locked -p tensor-engine --features cuda --test gpu_graph -- --ignored`.
