# Memory management

The caller owns all input and output buffers. The runtime borrows them for
one synchronous call to `execute`. It allocates temporary storage for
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
