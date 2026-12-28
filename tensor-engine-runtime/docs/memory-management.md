# Memory management

The caller owns all input and output buffers. The runtime borrows them for
one synchronous call to `execute`, `execute_with` or `execute_on`. It allocates temporary storage for
intermediate results and releases it before returning.

## Allocate for a batch

Resolve the graph once per combination of input descriptors. The descriptor
describes a single value. The row count belongs to the execution.

| Buffer | Stored tensors for a batch of N rows | Lifetime |
| --- | ---: | --- |
| Shared input | 1 | Through the call |
| Per-row input marked constant | 1 | Through the call |
| Other per-row input | N | Through the call |
| Caller output, including a shared result | N | Caller-controlled |
| Materialized shared intermediate | 1 | Until its last reader |
| Materialized per-row intermediate | N | Until its last reader |

All batches report the same logical row count, even when storing one value.
Pass every input in graph order and every output in output order.
A shared input requires `is_constant: true`. Use `descriptor.byte_size(count)`
with the stored count and allocate for the exact dtype and alignment.

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "(graph (per_row x Float32) (output (mul x 2)))".parse()?;
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        rows: 3, is_constant: true,
        data: BufferView::from_slice(&[1.0f32, 2.0]),
    };
    let plan = graph.resolve(std::slice::from_ref(&input.descriptor))?;
    let descriptor = plan.output_descriptors()[0].clone();
    let rows = input.rows;
    let mut data = vec![0.0f32; descriptor.byte_size(rows)? / size_of::<f32>()];
    execute(&plan, &[input], &mut [TensorBatchOutput {
        descriptor, rows, data: MutableBufferView::from_slice(&mut data),
    }])?;
    assert_eq!(data, [2.0, 4.0, 2.0, 4.0, 2.0, 4.0]);
    Ok(())
}
```

## Storage planning

The runtime checks output descriptors, row counts and buffer layouts before
executing operators. It checks the sizes of required intermediates during
planning, before writing any output. A batch with zero rows still undergoes
input and output checks.

A reshape borrows its operand's storage. A contiguous slice of one stored
row can borrow a subrange. For a gather of whole matrices used only as the
right operand of eligible matrix products, the CPU kernel reads the selected
matrices in place. Other operators may materialize an intermediate.

The planner tracks the final reader of each underlying buffer, including
readers through views. A result with a single destination and no other
readers can be computed directly into that destination. Otherwise it may
need a final copy. Freed scratch buffers can be reused during this call.
The pool limits retained free capacity to 32 MiB. Live intermediates and
kernel workspaces are additional memory.

## Failures and reuse

Inputs must remain initialized and immutable. Outputs must be writable and
disjoint from inputs and from each other. On success every output byte is
initialized. On failure discard all outputs. For example, an out-of-range
gather index can be discovered after another result has been written.

Use distinct output buffers for concurrent calls. For a stateful algorithm,
pass state in and return its successor. For example, keep the previous KV
cache alive until the call succeeds, then hand the new cache to the next call.
If a tensor shape changes, resolve again before allocating the next outputs.

## Placement on one device

[`execute_on`] accepts a synchronous [`Device`] and a byte budget. It uses
the same validated storage plan as [`execute`]. The existing [`execute_with`]
path continues to handle cached matrix products independently.

For each operation the device reports the workspace it needs, or declines
the operation. To run on the device, all distinct operand allocations, the
result and the workspace must fit together. A view can pin a larger parent
allocation. Repeated operands and views of the same storage count only once.
A constant input occupies a single stored row. The budget covers logical
bytes within this call, excluding host memory, allocator overhead, other
calls and any backend-specific caches.

The runtime releases buffers at their final use. Under pressure it first
drops device copies that still have a host copy. It then copies live
device-only values to host scratch before releasing their device buffers.
Within each group the value needed farthest in the future goes first.
An evicted value returns to the device only when an operation needs it.

For example, adding a scalar F32 value to itself needs eight device bytes
for the input and output, assuming no workspace. Adding two distinct F32
scalars needs twelve. With an eight-byte budget the CPU handles the second
operation and a later operation may run on the device again.

A zero budget selects the CPU for the entire call. The CPU also handles
operations that the device declines, operations too large for the budget
and matrix products with implicit gather selections. A transfer or kernel
failure ends the call. The runtime never retries a failed kernel on the CPU.
The caller receives host outputs, and all per-call device buffers are
released on return.

## Keep weights across calls

Use one `DeviceSession` per device to reuse immutable shared inputs.
Provide the host buffers on every call so the CPU can still run a step.
Give each shared input a 16-byte content key in graph input order. Use
`None` for mutable data. Change the key when bytes change, even when
reusing the same allocation or switching graphs. The runtime checks the
input position, key, shape and dtype. It trusts the caller to identify
contents and never hashes the weights. Per-row inputs are never cached.

This example assumes the graph declares features first and weights second.
The caller supplies a unique weight revision and a fresh batch each time.

```rust
use tensor_engine_core::{TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{Device, DeviceSession};

fn run_batch<D: Device>(
    session: &mut DeviceSession<'_, D>,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    outputs: &mut [TensorBatchOutput<'_>],
    weight_revision: [u8; 16],
) -> Result<(), TensorError> {
    let keys = [None, Some(weight_revision)];
    session.execute(graph, inputs, &keys, outputs, 64 * 1024 * 1024)
}
```

Create the session with `DeviceSession::new(&mut device)` outside the
batch loop. Weights enter the cache only on device use. Their bytes count
against the same budget as intermediate results, inputs and workspace.
A finished weight can yield its space to the next operation. Retention at
the end of a call does not guarantee a hit on the next call.

Inspect `session.cached_bytes()` between calls. A budget smaller than the
retained total clears the cache before placement. A zero budget, an error,
`session.clear()` or dropping the session releases all retained buffers.
The original `execute_on` remains a single-call API.
