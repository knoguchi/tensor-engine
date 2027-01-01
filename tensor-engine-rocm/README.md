# tensor-engine-rocm

> **ROCm support is experimental.** We have tested this backend only in
> PantheonSim. We have never tested it on a physical AMD GPU.

Run products, computation graphs and column decoders on an AMD GPU on Linux.
This crate shares the Rust dispatch, graph planner integration, caches and
pipeline implementations with the CUDA backend. It uses HIP streams,
events, device memory and executable graphs. The Int8 and packed Q8 kernels
use AMD-compatible code in place of NVIDIA inline assembly. Shuffle widths
are explicit for both wave32 and wave64 devices.

## Build

Install the ROCm HIP compiler and runtime. Set `HIPCC` to the compiler path
if it is outside `PATH` and `$ROCM_PATH/bin` (default `/opt/rocm/bin`).
For a machine without a local GPU, set `HIP_ARCH` to the deployment target.
For example, build for an MI300X with

```sh
export HIP_ARCH=gfx942
cargo build --locked --release -p tensor-engine-rocm
cargo build --locked --release -p tensor-engine --features rocm
```

Without an explicit architecture, hipcc chooses the target. Without hipcc
the workspace can still build and run CPU tests, but opening a ROCm device
requires rebuilding with the compiler. The dynamic loader must find
`libamdhip64.so` at runtime. Install rocBLAS for accelerated dense and
strided batched products. If `librocblas.so` is unavailable, the backend
runs the corresponding HIP kernels. `Device::has_rocblas()` reports whether
the device has a BLAS handle. Allow additional space for the HIP context
and rocBLAS handle outside the runtime's tensor budget.

## Benchmark on an AMD GPU

On Linux with Rust 1.92 or newer, a working ROCm installation including
`hipcc`, and access to the GPU, run this from the workspace root.

```sh
cargo run --locked --release -p tensor-engine-rocm --example rocm-bench
```

The benchmark uses device 0. It checks every output against the CPU before
timing each case. Inputs are chosen so the results are exactly representable.
The `q8_1` row uses Q8_0 weights with Q8_1 activations. Timings are medians
of 11 calls after warmup. GPU times include input upload and result download
and exclude the initial weight upload. Speedup is CPU time divided by GPU time.

When sharing results, include the terminal output, GPU model and ROCm version.
For a small correctness check without timing, append `-- --smoke`.

## Resident graph products

Use `Device::new()?.with_bf16_cache(bytes)?` to reserve a bounded cache for
BF16 copies of uploaded matrices and a shared conversion buffer. Subtract
this allowance from the device budget passed to the graph executor. The
minimum reservation is 32 KiB. Original Float32 matrices remain available
for other operations. The optional cache can change rounding and predictions.

Eligible products use Float32 accumulation. Column vectors keep their
Float32 values. Matrix products round both operands to BF16 and use a
tiled HIP kernel even when rocBLAS is unavailable. Narrow matrix-vector
products and products outside the cache can run entirely in Float32.
For a bank selected by UInt32 row IDs, the expression provider can also
multiply the chosen matrices directly by shared or per-index Float32
columns without materializing a gathered bank.

## Direct products

Use `Device::new()` for device zero or `Device::with_ordinal(1)` for the
second visible device. Upload a shared K×N matrix once and multiply batches
of K-vectors or M×K matrices by it. A shared left operand repeats across rows.

The direct API supports Float32, Float64, same-type integers and Float32
times Int8 or Q8_0. Use `upload_q81` to opt into binary16 activation scales
for Q8_0 weights. Use `upload_grouped_q81` for a bank of matrices.

```rust,no_run
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_rocm::Device;

fn main() -> Result<(), TensorError> {
    let device = Device::new()?;
    let weights = device.upload(&TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2, 1]),
        data: BufferView::from_slice(&[2f32, 3.]),
        rows: 2,
        is_constant: true,
    })?;
    let x = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        data: BufferView::from_slice(&[1f32, 2., 3., 4.]),
        rows: 2,
        is_constant: false,
    };
    let mut y = [0f32; 2];
    device.matmul(&x, &weights, &mut TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [1]),
        data: MutableBufferView::from_slice(&mut y),
        rows: 2,
    })?;
    assert_eq!(y, [8., 18.]);
    Ok(())
}
```

## Graphs

In the [runtime classifier](../tensor-engine-runtime/README.md#example),
replace the call to `execute` with

```rust,ignore
let mut device = tensor_engine_rocm::Device::new()?;
tensor_engine_runtime::execute_on(&resolved, &inputs, &mut outputs, &mut device, 64 << 20)?;
```

The runtime keeps eligible intermediates on the device subject to the
budget. Use `DeviceSession` with cache keys for persistent shared inputs,
`Expressions` for fusion, or `CachedDevice` with `execute_with` for selected
constant products. Unsupported graph operations fall back to the CPU.
Transfer and execution errors propagate to the caller. The portable
Granite graph accepts the ROCm device through `Granite::device_session`.
The separate CUDA-specific fused Granite decoder remains CUDA-only.

`GraphPipeline` captures fixed shapes for replay. `GroupedPipeline` stages
batches of routed Q8 products. `Decoder` decodes ALP and T64 blocks on a
caller-supplied HIP stream. The [C API](../tensor-engine/docs/c-api.md#select-a-gpu)
accepts HIP pointers and streams when built with `--features rocm`.

## Validation

On a Linux ROCm host with rocBLAS, run the hardware tests serially so
graph captures have exclusive use of their context.

```sh
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --locked -p tensor-engine-rocm -- --include-ignored --test-threads=1
cargo test --locked -p tensor-engine --features rocm -- --include-ignored --test-threads=1
```
