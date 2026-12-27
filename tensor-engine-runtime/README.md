# tensor-engine-runtime

[![crates.io](https://img.shields.io/crates/v/tensor-engine-runtime.svg)](https://crates.io/crates/tensor-engine-runtime)
[![docs.rs](https://docs.rs/tensor-engine-runtime/badge.svg)](https://docs.rs/tensor-engine-runtime)

Execute a [resolved graph](https://crates.io/crates/tensor-engine-ir) on a batch
of rows. The runtime plans temporary storage and calls the
[CPU kernels](https://crates.io/crates/tensor-engine-cpu).

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

Read the [Memory management guide](docs/memory-management.md) or open the [crate documentation](https://docs.rs/tensor-engine-runtime/).

## Example

A linear classifier that returns the probabilities and the best class for each row:

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "
    (graph
      (shared weights Float32 (3 2))
      (shared bias Float32 (2))
      (per_row features Float32)
      (let* ((scores (add (matmul features weights) bias)))
        (output (softmax scores)
                (top_k_indices scores 1))))
    "
    .parse()?;

    let rows = 2;
    let input = |shape: &[usize], data, is_constant| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data,
        rows,
        is_constant,
    };
    let inputs = [
        input(&[3, 2], BufferView::from_slice(&[1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]), true),
        input(&[2], BufferView::from_slice(&[2.0f32, 0.0]), true),
        input(&[3], BufferView::from_slice(&[1.0f32, 2.0, 3.0, 0.0, 3.0, 0.0]), false),
    ];

    // The types of the results follow from the types of the inputs.
    let types: Vec<_> = inputs.iter().map(|input| input.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;

    let mut probabilities = [0.0f32; 4];
    let mut classes = [0u32; 2];
    let mut outputs = [
        TensorBatchOutput {
            descriptor: resolved.output_descriptors()[0].clone(),
            data: MutableBufferView::from_slice(&mut probabilities),
            rows,
        },
        TensorBatchOutput {
            descriptor: resolved.output_descriptors()[1].clone(),
            data: MutableBufferView::from_slice(&mut classes),
            rows,
        },
    ];
    execute(&resolved, &inputs, &mut outputs)?;

    assert_eq!(classes, [0, 1]);
    assert!((probabilities[0] - 0.731).abs() < 0.001);
    Ok(())
}
```

## Running a batch

Resolve the graph with the descriptors of all inputs, including unused ones. Reuse the
resolved graph for batches with those same descriptors. For each output descriptor,
allocate `descriptor.byte_size(rows)?` bytes with the alignment required by its dtype.

All batches have the same logical row count. A shared input must be constant. A per-row
input may also be constant if the column repeats one value. A constant input stores one
tensor. Each output stores one tensor per row, even when every row has the same value.
If execution fails, discard all outputs.

## How it runs a graph

- Shared intermediate results are computed once per batch.
- Values that no output needs are not computed.
- The memory of intermediate results is reused.
- Scratch storage is released after each call. State such as a KV cache is an input and an output.

## Device placement

Use `execute_on` with a synchronous `Device` implementation and a device
memory budget in bytes. The runtime can keep intermediate results on the
device across consecutive operations and run unsupported operations on
the CPU. See [memory management](docs/memory-management.md#placement-on-one-device)
for the placement rules. The existing CUDA `MatmulAccelerator` still uses
`execute_with`. For graph execution, pass `tensor_engine_cuda::Device` on Linux
or `tensor_engine_metal::Device` on macOS. Both support dense Float32 products
with a shared right matrix, scalar constants, Add, Mul, Exp, Sqrt and Reciprocal.
Consecutive supported operations can keep intermediates on the GPU. Each
operation completes synchronously. Nonzero view offsets, empty tensors,
unsupported broadcasts and other operations use the CPU.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)
