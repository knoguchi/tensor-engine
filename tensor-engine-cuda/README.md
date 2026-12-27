# tensor-engine-cuda

[![crates.io](https://img.shields.io/crates/v/tensor-engine-cuda.svg)](https://crates.io/crates/tensor-engine-cuda)
[![docs.rs](https://docs.rs/tensor-engine-cuda/badge.svg)](https://docs.rs/tensor-engine-cuda)

Run matrix products and graph operations on an NVIDIA GPU on Linux.
This crate exposes its device API only on that platform.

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

## Device memory

Keep the `DeviceMatrix` alive to reuse its weights. Each `Device::matmul`
call uploads the left operand, waits for the GPU and returns the result to
host memory. Floating-point sums can differ slightly from CPU results.

Use `Float32` with `Float32`, `Int8` or `Q8_0` weights, or `Float64` with
`Float64` weights. The build script compiles kernels to PTX. Set `NVCC`
if nvcc is outside `PATH` and `/usr/local/cuda/bin`. A build without nvcc
can run CPU tests, but opening a device requires embedded PTX and a working
CUDA driver.

## Graph execution

Pass a mutable `Device` to `tensor_engine_runtime::execute_on`. The runtime
manages separate buffers for each call. See the [backend guide](https://knoguchi.github.io/tensor-engine/docs/backends.html)
for supported graph operations and hardware tests.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
