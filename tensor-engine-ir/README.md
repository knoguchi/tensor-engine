# tensor-engine-ir

[![crates.io](https://img.shields.io/crates/v/tensor-engine-ir.svg)](https://crates.io/crates/tensor-engine-ir)
[![docs.rs](https://docs.rs/tensor-engine-ir/badge.svg)](https://docs.rs/tensor-engine-ir)

Graphs of tensor operations: a text format, type checks, and the shape of every value. It doesn't compute anything;
[`tensor-engine-runtime`](https://crates.io/crates/tensor-engine-runtime) does.

Part of [Tensor Engine](https://github.com/knoguchi/tensor-engine), a tensor library that runs inside databases.

## The graph language

A graph is written like LISP. This is a linear classifier:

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
- A comment starts with `;` and ends with the line.

The types are `Float32`, `Float64`, `UInt32`, `Int8` and `Q8_0`.

## Operators

`a`, `b` and `indices` are tensors: a name or another expression. The rest are plain numbers. Axes count from 0.

| expression | result |
|---|---|
| `(matmul a b)` | matrix product |
| `(add a b)` | `a + b`, element by element |
| `(mul a b)` | `a × b`, element by element |
| `(exp a)` | `e` to the power of each element |
| `(sqrt a)` | square root of each element |
| `(reciprocal a)` | `1 / a` for each element |
| `(softmax a)` | probabilities along the last axis |
| `(reduce_sum a axis)` | sum along an axis, whose size becomes 1 |
| `(concat a b axis)` | `a` and `b` joined along an axis |
| `(slice a axis start length)` | a part of an axis |
| `(reshape a sizes...)` | the same elements in another shape |
| `(transpose a axes...)` | the axes in another order |
| `(gather a indices axis)` | the positions of an axis that `indices` lists |
| `(top_k_values a k)` | the `k` largest elements along the last axis |
| `(top_k_indices a k)` | their positions |
| `(dequantize a)` | `Int8` or `Q8_0` converted to `Float32` |
| `(scalar type number)` | a constant |

`add` and `mul` also take a number: `(add scores 2.5)` adds 2.5 to every element. They repeat a dimension of size 1
to fit the other operand, like NumPy.

In `reshape`, `(size 0)` keeps the size of axis 0, and `_` is whatever is left.

The [specification](https://github.com/knoguchi/tensor-engine/blob/main/docs/TENSOR_IR_SPEC.md) has the exact rules.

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

[Apache License 2.0](https://github.com/knoguchi/tensor-engine/blob/main/LICENSE)
