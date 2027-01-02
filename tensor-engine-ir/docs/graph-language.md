# Graph language

A graph describes a computation for one row. It is a UTF-8 S-expression.
Parse it into a `Graph`, resolve the input descriptors, then use the result
to size the output buffers. Parsing and resolution require no tensor data.

## Example

```rust
use tensor_engine_core::{DType, TensorDescriptor, TensorError};
use tensor_engine_ir::Graph;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "(graph
        (shared w Float32 (3 2))
        (shared bias Float32 (2))
        (per_row x Float32)
        (let* ((scores (add (matmul x w) bias)))
          (output (softmax scores) (top_k_indices scores 1))))".parse()?;
    let resolved = graph.resolve(&[
        TensorDescriptor::new(DType::Float32, [3, 2]),
        TensorDescriptor::new(DType::Float32, [2]),
        TensorDescriptor::new(DType::Float32, [3]),
    ])?;
    assert_eq!(resolved.output_descriptors(), &[
        TensorDescriptor::new(DType::Float32, [2]),
        TensorDescriptor::new(DType::UInt32, [1]),
    ]);
    Ok(())
}
```

The two outputs share one computation of `scores`. For scores `[6, 5]` the
probabilities are approximately `[0.731, 0.269]` and the winning index is `[0]`.

## Syntax and binding

```text
graph       = "(" "graph" input* (body | loop) ")"
input       = "(" ("shared" | "per_row") name dtype shape? ")"
shape       = "(" dimension* ")"
body        = output | "(" "let*" "(" binding* ")" output ")"
binding     = "(" name value ")"
output      = "(" "output" value+ ")"
value       = name | operation
loop        = "(" "loop" limit "(" ("(" name start ")")* ")" steps ")"
start       = name | "(" "zeros" dtype shape ")"
steps       = step | "(" "let*" "(" binding* ")" step ")"
step        = "(" "next" value* ")" ("(" "until" value ")")? "(" "collect" sample? value+ ")"
sample      = "(" "every" positive_u32 "last"? ")"
```

- A semicolon starts a comment through the end of the line. Names begin with
  a letter or underscore, cannot be numbers, and can be defined only once.
- `shared` declares one value for a batch. `per_row` permits a different value
  per row. Rust callers bind all inputs in declaration order. C model calls
  bind the shared subset at load time and the per-row subset at execution.
- Dimensions are nonnegative integers. Omit the shape to defer it until
  resolution. Write `()` for a scalar. Input and result ranks are limited to eight.
- `let*` binds values in order. A binding can refer to earlier names.
  Expressions may nest up to 100 operators. Fan-out does not require nesting.
- Output order is significant. Every output must be an operator result.
  An input passed through a name is still an input.
- `GraphBuilder` constructs the same representation from Rust. `Graph::to_string`
  generates names for values. Save the source separately if names or comments matter.

## Operator reference

Axes are zero-based. Floating types are `Float32` and `Float64`. Plain types
also include the integers `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`, `UInt16`,
`UInt32` and `UInt64`. Unless specified, an operation preserves
the input dtype. Parameters such as axes and lengths are integer literals.

| Expression | Result and constraints |
| --- | --- |
| `(scalar dtype number)` | A floating-point scalar of the given type. |
| `(add a b)`, `(mul a b)` | Elementwise sum or product with broadcasting. Operand types must match. For floats one operand may be a numeric literal. |
| `(sub a b)` | Floating-point subtraction with the same broadcasting and literal rules as `add`. |
| `(max a b)`, `(min a b)` | Elementwise larger or smaller number, with the operands of `add`. If one is NaN, the other one. |
| `(less a b)`, `(equal a b)` | Elementwise comparison, with the operands of `add`. One if it is true and zero otherwise, in the type of the operands. False for NaN. |
| `(keep a b)` | `a` where `b` is not zero, and negative zero elsewhere, with the operands of `add`. Negative zero changes no sum, so `(add (keep a c) (keep b (equal c 0)))` selects `a` or `b` by the condition `c`, also if they are infinite or NaN. |
| `(exp x)`, `(sqrt x)`, `(reciprocal x)`, `(abs x)` | Elementwise exponential, square root, reciprocal or absolute value of a floating tensor. |
| `(matmul a b)` | Matrix product. See the shape rules below. |
| `(reduce_sum x axis)` | Sum a tensor along an axis and keep that dimension at size one. |
| `(reduce_max x axis)`, `(reduce_min x axis)`, `(reduce_prod x axis)` | Largest or smallest element, or product, along an axis of a floating tensor, which stays at size one. The first two ignore NaNs, unless there is no number. |
| `(cumulative_sum x)`, `(cumulative_max x)`, `(cumulative_min x)` | For each element of a floating tensor, the sum, largest or smallest of those up to it along the last axis. NaNs are as in the reductions. |
| `(softmax x)` | Normalize each slice along the last axis of a floating tensor. An all-negative-infinity slice yields NaNs. |
| `(concat a b axis)` | Join two plain tensors of equal dtype. All other dimensions must match. |
| `(slice x axis start length)` | Select the half-open range starting at `start` with the given length. The range must fit the axis. Both can be [sizes of inputs](#sizes-of-inputs). Plain types only. |
| `(reshape x dim ...)` | Preserve element count and order. Each dimension is a size, `(size axis)` from the input, or one inferred `_`. Plain types only. |
| `(transpose x axis ...)` | List every input axis once in output order. Plain types only. |
| `(gather x indices axis)` | Replace the selected axis with the shape of the `UInt32` indices. Indices must be in range. |
| `(scatter x indices updates axis)` | [Replace selected slices](#scatter-updates) in a copy of `x`. The last update to each destination wins. |
| `(scatter_add x indices updates axis)` | [Add selected slices](#scatter-updates) to a copy of `x` in index order. |
| `(top_k_values x k)` | Largest `k` values along the last axis of a floating tensor, in descending order. With `k` equal to the length, a stable sort. |
| `(top_k_indices x k)` | Corresponding `UInt32` positions. Ties favor earlier positions. NaNs come last. |
| `(conv2d x w)` or `(conv2d x w pt pb pl pr sh sw dh dw groups)` | [Two-dimensional convolution](#two-dimensional-convolution) with optional padding, stride, dilation and channel groups. |
| `(contains set x)` | For each `UInt32` element of `x`, one if `set` has it and zero otherwise, as `UInt32`. |
| `(convert x dtype)` | The elements of a plain tensor as numbers of another plain type. See [element types](#element-types). |
| `(to_uint32 x)` | The same as `(convert x UInt32)`. |
| `(dequantize x)` | Expand `Float16` or `BFloat16` to plain `Float32`, convert `Q8_0` using its block scales or cast plain `Int8` values to `Float32`. For `Int8`, the same as `(convert x Float32)`. |

## Scatter updates

Each entry `indices[j]` selects the destination slice for slice `j` of
`updates` along `axis`. Both operations preserve the shape of `x` and
leave the original tensor unchanged. The data and updates must be nonempty
Float32 tensors of the same shape except along `axis`, where the update
count must equal the length of the nonempty UInt32 index vector.

```text
(graph
  (per_row x Float32 (3))
  (shared indices UInt32 (4))
  (per_row updates Float32 (4))
  (output (scatter x indices updates 0)
          (scatter_add x indices updates 0)))
```

For `x = [10,20,30]`, `indices = [2,0,2,3]` and `updates = [1,2,4,8]`,
the results are `[2,20,4]` and `[12,20,35]`. Index 3 is out of range,
so both operations skip its update. Repeated destinations are processed
in increasing order of `j`, including each Float32 addition to the initial value.

## Two-dimensional convolution

Each logical row holds a Float32 image `[C,H,W]` or a stack `[N,C,H,W]`.
The Float32 filter has shape `[O,C/groups,KH,KW]`. Both channel counts
`C` and `O` must divide evenly into groups. Each group reads its own
contiguous range of input channels. For depthwise convolution set
`groups = C`. Shared filters apply to every row.

```text
(graph
  (per_row x Float32 (4 32 48))
  (shared w Float32 (8 2 3 3))
  (output (conv2d x w 1 1 1 1 2 2 1 1 2)))
```

This produces `[8,16,24]` per row. Each of the two groups maps two input
channels to four output channels. The four padding values specify top,
bottom, left and right. Stride and dilation each use height then width.
Omit all nine options for zero padding, unit stride and dilation, and
one group. Rust callers can use `GraphBuilder::conv2d(x, w, Conv2d::default())`.

The operation preserves the optional image axis and computes cross-correlation
without flipping the filter. It skips taps outside the image. The output height
is `1 + floor((H + pt + pb - 1 - (KH - 1) * dh) / sh)`. Width follows the
same rule. The dilated filter must fit the padded input. For bias, add a
broadcastable tensor of shape `[O,1,1]` to the result.

## Element types

| Operators | `Float32` | `Float64` | `UInt32` | `Int8` | `UInt8` | `Q8_0` | `Float16` | `BFloat16` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slice`, `reshape`, `transpose`, `concat` | yes | yes | yes | yes | yes |  |  |  |
| `gather` | yes | yes | yes | yes | yes | yes |  |  |
| `convert`, from and to | yes | yes | yes | yes | yes |  |  |  |
| `dequantize` |  |  |  | yes |  | yes | yes | yes |
| `add`, `mul`, `reduce_sum` | yes | yes | yes | yes | yes |  |  |  |
| Other arithmetic, comparisons, reductions, cumulative operators, `softmax`, `top_k` | yes | yes |  |  |  |  |  |  |
| `scatter`, `scatter_add` data and updates | yes |  |  |  |  |  |  |  |
| `conv2d` | yes |  |  |  |  |  |  |  |
| Same-storage `matmul` | yes | yes | yes | yes | yes |  | yes | yes |
| `matmul`, `Float32` on the left | yes |  |  | yes |  | yes | yes | yes |
| `matmul`, `Float64` on the left |  | yes |  |  |  |  |  |  |
| `contains` and indices of `gather`, `scatter`, `scatter_add` |  |  | yes |  |  |  |  |  |

`Float16` and `BFloat16` declare storage for Float32 elements. Either
side of a matrix product can use either encoding or plain Float32.
The result and accumulation are Float32. For other operators, explicitly
expand the stored values first. For example, this graph computes a
product and also sums each row of the input.

```lisp
(graph (per_row x Float16 (1 64))
       (shared w BFloat16 (64 32))
       (output (matmul x w) (reduce_sum (dequantize x) 1)))
```

Use the graph execution API on CUDA. The standalone CUDA
`DeviceMatrix` interface rejects half storage. GPU graph execution
requires zero-offset inputs and nonempty shapes within the kernel's
index limits. When the device cannot run a product, a session with
host inputs and CPU fallback enabled can use the portable CPU implementation.
Strict resident execution reports an error. K-axis streaming of these
encodings is unavailable.

The integers without a column are like `UInt8`. `Q8_0` in the place of a type
declares `Float32` elements with that [encoding](../../tensor-engine-core/docs/tensor-semantics.md#encodings).

Operators that move elements and the four same-type arithmetic operators
accept every plain type. Integer results [saturate at each operator boundary](../../tensor-engine-core/docs/tensor-semantics.md#arithmetic-precision).
Use `convert` to request a different output type or to call a float-only operator.

```lisp
(graph (per_row image UInt8)
    (output (mul (convert image Float32) 0.00392156862745098)))
```

`convert` to an integer type drops the fraction and then takes the closest number
that the type has: 300 becomes 255 as `UInt8`, and -1 becomes 0. NaN becomes 0.
This also holds between integer types. `convert` to a floating type rounds to
the nearest number, and `Float64` numbers beyond the range of `Float32` become
infinite.

`Q8_0` stores blocks instead of single elements. Use `dequantize` to get them.

## Shape rules

Broadcasting aligns trailing axes. Equal dimensions match, and missing
dimensions or dimensions of one expand to match the other operand.

- `[n] × [n, m]` gives `[m]`.
- For two tensors of rank at least two, the final dimensions are
  `[k, n] × [n, m] → [k, m]`. Leading axes broadcast. For example,
  `[2, 1, 3] × [2, 3, 4]` gives `[2, 1, 4]`.
- A vector on the left requires a rank-two right operand. Insert a size-one
  row axis to multiply against a batch of matrices.

`matmul` accepts matching plain types. A `Float32` left operand can also
use `Int8` or `Q8_0` weights. The result has the left operand's type.
For per-column scales use `(mul (matmul x weights) scales)` with plain `Int8`.

A Float32 product with `Int8` or `Q8_0` weights also rounds the left operand to 8 bits,
in groups of 32 elements. `(matmul x (dequantize weights))` does not round it.
With plain `Int8` weights, the CPU and CUDA backends compute this product from
the `Int8` elements, without memory for a `Float32` copy of the weights, unless
something else reads the result of `dequantize`.

A `Q8_0` tensor has at least two axes. Its penultimate dimension is a multiple
of 32. Gather whole matrices along a leading axis or select columns along
the last axis with a rank-one index tensor. To operate on individual rows,
dequantize first.

### Sizes of inputs

The start and length of a `slice` are integers, or depend on the shapes of
inputs: `(size x 0)` is the size of an axis of the input `x`, and `(add a b)`
and `(sub a b)` combine two sizes. A negative result is an error.

## Loops

A loop runs one graph many times, for example once per generated token. This
one multiplies `x` by a matrix until the position of the largest element is in
`stop`, and keeps the results of all steps in `history`:

```text
(graph
  (shared w Float32 (2 2))
  (per_row x Float32)
  (per_row stop UInt32)
  (loop 100 ((state x) (history (zeros Float32 (0 2))))
    (let* ((new (matmul state w))
           (largest (reshape (top_k_indices new 1) _)))
      (next new (concat history new 0))
      (until (contains stop largest))
      (collect largest))))
```

- **Limit.** The highest number of steps, an integer or a `per_row` input of
  type `UInt32` with one element.
- **States.** Each has a name and what it starts with: a `per_row` input, or
  `(zeros dtype shape)`, a plain tensor of zeros. A dimension of 0 makes it
  empty, for a state that grows, such as the KV cache of a language model. In a
  step, a state is an input, so `(size history 0)` is allowed. Its shape can
  change from step to step, but not the number of dimensions.
- **`next`.** The states of the next step, in order. The types must match. A
  `per_row` input or a state is allowed here too.
- **`until`.** Optional. A `UInt32` value with one element. If it is not zero, the
  loop ends, and this step collects nothing.
- **`collect`.** The outputs of the graph. Each joins the results of all steps
  along the first axis, so a result needs at least one axis. The other
  dimensions must stay the same. With no samples, the first one is zero.
- **Sampling.** By default every step contributes. Put `(every 8)` first
  inside `collect` to keep steps 8, 16, 24 and so on for all outputs.
  The stride is a positive UInt32 literal. `(every 8 last)` also keeps
  the limit step once, so a limit of 19 yields steps 8, 16 and 19.
  A step that triggers `until` never contributes. Skipping a sample does
  not skip computation, cancellation checks or state updates.

For example, with a vector of zeros as x, the four rows contain 8, 16,
24 and 32 respectively. Reshaping gives each sample a first axis of size 1.

```text
(graph (per_row x Float32)
  (loop 32 ((state x))
    (let* ((updated (add state 1.0)))
      (next updated)
      (collect (every 8) (reshape updated 1 _)))))
```

The loop is the last part of a graph, and there can be only one. Rust callers parse
it as a `Program`, whose `Graph` is a single step. The
[C API](../../tensor-engine/docs/c-api.md#keep-results-between-calls) runs it
with `te_model_run`. On a CUDA device, inputs and states stay in its memory. After each
step, the engine reads `until` if present. It reads history values only on sampled steps.

### Batch projections across loop steps

For example, given at least four rows of width 8, this loop returns
four running sums of projected rows. Each projection uses the same
matrix. The sum depends on the previous step.

```text
(graph (shared w Float32 (8 4)) (per_row x Float32)
  (loop 4 ((tail x) (sum (zeros Float32 (1 4))))
    (let* ((p (matmul (slice tail 0 0 1) w))
           (updated (add sum p)))
      (next (slice tail 0 1 (sub (size tail 0) 1)) updated)
      (collect updated))))
```

`te_model_run` automatically batches eligible Float32 products and reuses
invariant products. It caches the last input shapes and iteration count.
The first call can cost more, and keeping results live may increase peak
memory. Matrix kernels can change floating-point rounding. Loops with
`until`, a cancellation callback, unsupported operations or excessive
expansion use the step executor. The expansion limits are 8,192 input,
operator and collection slots across iterations and 64 MiB of live
operator results counted cumulatively, including views.

Rust callers can call `batch_loop` on the resolved first step with the
loop specification and trip count. Supply the first step's inputs and
initial states to the returned graph. Its outputs follow sample order
and then collection order. If the method returns `None`, run each step.

## When checks happen

Parsing checks syntax, declarations, operator types and statically known
shapes. Resolution checks every input descriptor, including unused ones,
and infers the shapes needed for the outputs. A change of input shape
requires resolution again. Values such as gather indices are checked at
execution. Use the error code for control flow and the message for context.

## Eliminate redundant graph operations

Call `ResolvedGraph::optimized()` after resolving the input shapes. Reuse
the resulting graph with the same input descriptors. The pass is optional
and runs before backend selection. It preserves positional inputs, shared
inputs, output order and repeated outputs. Rebuild any value-ID bindings
for the new graph.

```rust
use tensor_engine_core::{DType, TensorDescriptor, TensorError};
use tensor_engine_ir::Graph;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32)
        (output (mul x w) (abs (mul x w)) (mul x w)))".parse()?;
    let inputs = [
        TensorDescriptor::new(DType::Float32, [64, 128]),
        TensorDescriptor::new(DType::Float32, [128]),
    ];
    let optimized = graph.resolve(&inputs)?.optimized()?;
    let plan = optimized.resolve(&inputs)?;
    assert_eq!(plan.output_descriptors().len(), 3);
    assert_eq!(optimized.outputs()[0], optimized.outputs()[2]);
    Ok(())
}
```

The three products above share one result. The pass also composes adjacent
transposes and skips identity permutations, full slices and unchanged
reshapes. An output that would point directly to an input retains a copy
operation. Scalar keys preserve the sign of zero and NaN payload bits.
The pass keeps operand order and expressions such as `x * 0` and `x - x`
because infinities and NaNs can change their results.

## Batch independent vector products

Call `auto_batch()` once after resolving shapes to find independent
Float32 products that use the same matrix value on the right. The pass
combines vectors of shape `[K]` or `[1, K]` within each logical row.
It preserves input order, output order and output ranks. It never combines
a product with another that depends on it.

```rust
use tensor_engine_core::{DType, TensorDescriptor, TensorError};
use tensor_engine_ir::Graph;

fn main() -> Result<(), TensorError> {
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32)
        (shared w Float32) (output (matmul x w) (matmul y w)))".parse()?;
    let inputs = [
        TensorDescriptor::new(DType::Float32, [8]),
        TensorDescriptor::new(DType::Float32, [8]),
        TensorDescriptor::new(DType::Float32, [8, 4]),
    ];
    let original = graph.resolve(&inputs)?;
    let batched = original.auto_batch();
    let plan = batched.as_ref().unwrap_or(&graph).resolve(&inputs)?;
    assert_eq!(plan.output_descriptors(), original.output_descriptors());
    Ok(())
}
```

Reuse the returned graph for the same shapes. Consecutive rows sliced from
one matrix can share their source. Separate buffers need packing and may
raise peak memory. On CUDA, `session.set_fusion(tensor_engine_cuda::PackRows)`
combines compatible concatenations of up to 256 rows for a single logical
row. This selects the session's fusion provider. Matrix kernels may round
differently from individual vector products.

## Select a matrix for each row

Use `GraphBuilder::grouped_matmul(rows, bank, ids)` or the equivalent
graph below. A bank holds E matrices of shape K × N. Each of the T rows
selects C matrices by zero-based UInt32 ID.

```text
(graph (per_row rows Float32 (16 1 1 64))
       (shared bank Float32 (8 64 128))
       (per_row ids UInt32 (16 2))
       (output (matmul rows (gather bank ids 0))))
```

The output shape is `[16,2,1,128]`. Each pair of results follows the
order of its IDs. Repeated IDs are valid and unused matrices are allowed.
For separate vectors per choice use `[16,2,1,64]` as the input shape.
An ID outside the bank produces an index error.

With one logical batch row, a shared Float32 bank and contiguous inputs
at offset zero, CUDA and Metal can consume resident IDs directly. Keep
the gather private to the product. The grouped path accepts up to 65,535
row-choice pairs. The GPU groups matching rows within windows of 32 and
writes each product back to its original position. For widths of at least
64 columns divisible by four, CUDA can reuse each input value across four
adjacent columns. The matrix bank and output must both start on a 16-byte
boundary. Other widths and alignments use scalar loads. Floating-point sums
can round differently from separate products.

For eligible inputs the device uses individual products when T is one
or when the number of matrix slots across windows, E × ceil(T × C / 32),
is at least T × C. Use `Device::with_grouped_rows(false)` to request
individual GPU products and `grouped_row_dispatches()` to count launches
of the grouped path.

## Read a slice or permutation directly

With CUDA or Metal expression fusion enabled, a Float32 elementwise
operation can read the original storage through a chain of transposes and
fixed-start slices. For example, this graph selects columns 2 through 5,
swaps the first two axes and adds a four-element bias.

```text
(graph (per_row x Float32 (3 8 7))
       (shared bias Float32 (4))
       (output (add (transpose (slice x 2 2 4) 1 0 2) bias)))
```

The result has shape `[8,3,4]`. The `StridedView` profile entry means
the consumer used the original buffers. Either operand may be a view.
A graph output or a reader that requires contiguous data can still cause
a separate copy. For this path, count the logical batch as one extra axis
when it has more than one row. The limit is eight axes.
