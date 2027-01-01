# tensor-engine-metal

[![crates.io](https://img.shields.io/crates/v/tensor-engine-metal.svg)](https://crates.io/crates/tensor-engine-metal)
[![docs.rs](https://docs.rs/tensor-engine-metal/badge.svg)](https://docs.rs/tensor-engine-metal)

Run matrix products and graph operations on a Metal device on macOS.
This crate exposes its device API only on that platform.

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

## Device memory

Keep the `DeviceMatrix` alive to reuse its weights. Each `Device::matmul`
call uploads the left operand, waits for the GPU and returns the result to
host memory. Floating-point sums can differ slightly from CPU results.

For integer products, use the same integer type on both sides. All eight
integer types use the same wide accumulation as graph products.
Use `Float32` with `Float32`, `Int8` or `Q8_0` weights. For two `Float64`
operands, Metal uses software binary64 with a single rounding per
multiply-add. Graphs also support `add`, `sub`, `mul`, `reduce_sum`,
`reduce_prod`, `reduce_min` and `reduce_max` in software. These operations
can keep intermediate results on the GPU. Isolated host calls were slower
than CPU on the M4 Pro for all tested sizes.

## Automatic Float64 placement

For a host graph on an Apple M4 Pro, create a session with
`let mut session = device.automatic_session();` and call `session.execute`.
The runtime considers the costs of the whole graph, including intermediate
copies and the final download. Use `session.set_profiling(true)` to inspect
`session.profile()` and `session.resources()` after execution.

Other device names use capacity-based placement. Use `DeviceSession::new`
for the original policy or strict backend inspection. You can install
a custom `CostModel` with `session.set_cost_model`. The built-in profile
is available separately as `tensor_engine_metal::m4_pro_float64_costs()`.
Direct products and resident-output calls keep their original semantics.

## Matrix products

`Float32` products use `MPSMatrixMultiplication` of Metal Performance
Shaders, whose kernels Apple tunes for each GPU. Many small matrices, and a
constant left operand that repeats for many rows, use a kernel of this crate.
Products with `Int8` and `Q8_0` weights have their own kernels too. For more
than a few rows, these use the matrix instructions of Apple GPUs (M1 and later).

## Graph execution

Pass a mutable `Device` to `tensor_engine_runtime::execute_on`. The runtime
manages separate buffers for each call. See the [backend guide](https://knoguchi.github.io/tensor-engine/docs/backends.html)
for supported graph operations and hardware tests.

The operations of a graph wait in a queue on the GPU, and the CPU waits only
when it needs a result. With a profile, it waits for every operation. The
device keeps released buffers for the next graph, and frees those that it did
not use.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)

## Graph fusion

For a resolved graph and logical row count, create
`let cache = tensor_engine_metal::Expressions::new(&graph, rows);`
before creating the device session. Register it with
`session.set_fusion(&cache);`. A session without this registration runs
the ordinary kernels.

Use the cache only for the graph that created it. For a new resolution
of the same graph, rebuild the cache when `cache.matches(&graph, rows)`
returns false. The first execution compiles each selected kernel.
Subsequent calls bind the current input buffers and row strides.
The C interface maintains one resolution per loaded model and releases
the pipelines when the model or device is dropped.

For one logical row, a map expression can read neighbors directly from
a Float32 vector via same-length UInt32 index vectors. The planner keeps
a separate Gather when another consumer or a graph output needs it.
Out-of-range indices still report an error at completion. The cache can
also fuse a final-axis Float32 RMS normalization with its scale, epsilon
and weight. Narrow axes continue to use the existing reduction path.

## Ordered matrix updates

Use `Device::enqueue_rank_one_scan` for an adaptive filter with a dense
Float32 state. All input buffers must belong to the same Metal queue.
Pass a `RankOneScan` with shape `[steps, streams, rows, columns]` and
row-major data. Each stream starts with its own matrix S. At each step
the kernel computes

```text
S = decay * S
S = S + outer(key, gain * (target - transpose(key) * S))
output = transpose(query) * S
```

The call returns a new final state and all outputs. Use the first buffer
as the next scan's initial state without a host copy. Finish the queue
before consuming results on the host. The state supports 1 through 128
rows on a 32-lane SIMD pipeline. Reduction order can affect rounding.

With one logical row, `ResidentPipeline` also detects this recurrence in
ordinary Float32 graphs. Export the final state and use the projection
from each step. For multiple steps, slice each time-major input in order,
reshape each slice, and concatenate the projections on axis zero. The
matcher expects a transposed key for prediction and subtraction expressed
as addition of the prediction multiplied by scalar −1. Exposing intermediate
states or changing the order of slices keeps the original operations.
Check `ResidentPipeline::scan_dispatches()` before and after submission
to see how many scans ran, including cached plans.
