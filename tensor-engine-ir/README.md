# tensor-engine-ir

[![crates.io](https://img.shields.io/crates/v/tensor-engine-ir.svg)](https://crates.io/crates/tensor-engine-ir)
[![docs.rs](https://docs.rs/tensor-engine-ir/badge.svg)](https://docs.rs/tensor-engine-ir)

Parse a tensor graph, check its types and determine output shapes before allocating
memory. Use [`tensor-engine-runtime`](https://crates.io/crates/tensor-engine-runtime)
to evaluate the graph.

Read the [Graph language guide](docs/graph-language.md) or open the [crate documentation](https://docs.rs/tensor-engine-ir/).

## The graph language

Write the computation for one row as an S-expression. This classifier
shares the same weights and bias across all rows.

```lisp
(graph
  (shared weights Float32 (3 2))
  (shared bias Float32 (2))
  (per_row features Float32)
  (let* ((scores (add (matmul features weights) bias)))
    (output (softmax scores)
            (top_k_indices scores 1))))
```

- **`shared`** and **`per_row`** declare the inputs, with a name, a type and a shape. A `shared` tensor is the same for
  all rows, like the weights of a model. A `per_row` tensor is different in each row. `(3 2)` is a 3 × 2 matrix.
  Without a shape, it comes from the data.
- **`let*`** gives names to results, so that they can be used more than once. Each name can use the names before it.
- **`output`** lists the results.
- **`loop`** runs the graph step by step, for example once per generated token. See [Loops](docs/graph-language.md#loops).
- A comment starts with `;` and ends with the line.

The types are `Float32`, `Float64`, the integers from `Int8` to `UInt64`, and `Q8_0` for `Float32` weights in blocks of 8-bit numbers.

The [operator reference](docs/graph-language.md#operator-reference) covers shape rules,
broadcasting, matrix products, indexing and 8-bit weights.

## Example

```rust
use tensor_engine_core::{DType, TensorDescriptor, TensorError};
use tensor_engine_ir::Graph;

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

    // The types of the inputs, in the order of their declarations.
    let resolved = graph.resolve(&[
        TensorDescriptor::new(DType::Float32, [3, 2]),
        TensorDescriptor::new(DType::Float32, [2]),
        TensorDescriptor::new(DType::Float32, [3]),
    ])?;

    assert_eq!(
        resolved.output_descriptors(),
        [
            TensorDescriptor::new(DType::Float32, [2]),
            TensorDescriptor::new(DType::UInt32, [1]),
        ]
    );

    // An error names the line.
    let error = "(graph\n  (output x))".parse::<Graph>().unwrap_err();
    assert!(error.to_string().contains("line 2"));
    Ok(())
}
```

`GraphBuilder` builds the same graphs from Rust code, and `to_string` turns a graph into text.

## License

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/develop/LICENSE)
