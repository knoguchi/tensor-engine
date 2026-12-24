# tensor-engine-runtime

[![crates.io](https://img.shields.io/crates/v/tensor-engine-runtime.svg)](https://crates.io/crates/tensor-engine-runtime)
[![docs.rs](https://docs.rs/tensor-engine-runtime/badge.svg)](https://docs.rs/tensor-engine-runtime)

Runs graphs of tensor operations on batches of rows. The graphs come from
[`tensor-engine-ir`](https://crates.io/crates/tensor-engine-ir), and the operators from [`tensor-engine-cpu`](https://crates.io/crates/tensor-engine-cpu).

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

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

## How it runs a graph

- Values that depend only on `shared` inputs are computed once, not once per row.
- Values that no output needs are not computed.
- The memory of intermediate results is reused.
- Nothing is kept after the call. State, such as the KV cache of a language model, is an input and an output.

The [Granite example](https://github.com/knoguchi/tensor-engine/blob/main/tensor-engine-runtime/examples/granite/main.rs) runs a complete language model.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)
