# Tensor IR Specification v0.2

**Status:** Approved for implementation\
**Date:** 2026-12-23\
**Scope:** Tensor IR: inputs, generic operators, validation, and
execution on the CPU backend.\
**Related:** `tensor_core_semantics_specification_v0.1.md` (operator
semantics, batches, memory contract, error codes)

Marks: **[D]** decided, **[P]** proposed, **[R]** replaceable
implementation choice.

------------------------------------------------------------------------

## 1. Role

**[D]** Tensor IR is the contract between a database adapter and the
Tensor Engine. An adapter builds a graph or passes one as text (section 7);
the engine validates and executes it.

**[D]** The IR describes computation only. It contains no:

-   tensor data, memory addresses, or buffer sizes
-   CPU, device, or node information
-   batch size or row count
-   NULL handling, which belongs to the adapter

**[D]** Operators have per-row semantics. Batching happens at execution.

------------------------------------------------------------------------

## 2. Crates

  Crate                    Contents                       Depends on
  ------------------------ ------------------------------ -------------------------
  `tensor-engine-ir`       Types, graph, builder,         `tensor-engine-core`
                           static checks, `resolve`
  `tensor-engine-runtime`  `execute`                      `tensor-engine-core`,
                                                          `tensor-engine-ir`,
                                                          `tensor-engine-cpu`

**[D]** `tensor-engine-ir` must not depend on a backend.

**[R]** `tensor-engine-runtime` calls `tensor_engine_cpu::matmul` directly. A
backend trait is introduced together with the second backend.

**[D]** The existing `matmul` and `validate_matmul` APIs do not change.

**[D]** The IR has generic operators only. Model structures, such as
attention, normalization, or mixtures of experts, are composed of them by
whoever builds the graph.

------------------------------------------------------------------------

## 3. Types

``` rust
pub enum ShapeConstraint {
    Unknown,
    Fixed(Vec<usize>),
}

pub struct TensorType {
    pub dtype: DType,
    pub shape: ShapeConstraint,
}

pub enum Cardinality {
    PerRow,
    Shared,
}
```

-   **[D]** `Tensor(Float32)` maps to `Unknown`. `Tensor(Float32, [768])`
    maps to `Fixed([768])`.
-   **[D]** `Unknown` means that neither rank nor dimensions are known.
    Partly known shapes are out of scope.
-   **[D]** `TensorDescriptor` describes actual data and is not used as
    an IR type.
-   **[D]** `Shared` means that the value is the same for every row. It
    is an attribute of a value, not a separate node. The value itself is
    supplied at execution.

------------------------------------------------------------------------

## 4. Graph

``` rust
pub struct ValueId(/* private */);

pub enum Node {
    Input { index: usize },
    MatMul { lhs: ValueId, rhs: ValueId },
    // and the operators of section 5
}

impl GraphBuilder {
    pub fn new() -> Self;
    pub fn input(&mut self, ty: TensorType, cardinality: Cardinality)
        -> ValueId;
    pub fn matmul(&mut self, lhs: ValueId, rhs: ValueId)
        -> Result<ValueId, TensorError>;
    // and one method for each other operator
    pub fn finish(self, outputs: impl Into<Vec<ValueId>>)
        -> Result<Graph, TensorError>;
}
```

-   **[D]** Operators are connected by `ValueId`, so an operator result
    can be an operand of a later operator.
-   **[P]** Every node defines exactly one value, and `ValueId` is that
    node's position. `MatMul` therefore stores no output id.
-   **[P]** Operands must already exist when a node is added. Graphs are
    acyclic and in execution order by construction.
-   **[P]** Input indexes follow the order of `input` calls. Execution
    binds tensors in that order.
-   **[D]** A graph has one or more outputs, and each must be an operator
    result. No output, or an `Input` as output, fails with
    `InvalidGraph`. A value may be output more than once.
-   **[D]** Model weights are `Shared` inputs. They have no node type of
    their own, because the IR contains no data.
-   **[P]** A `ValueId` outside the graph fails with `InvalidGraph`.
-   **[P]** `Graph` is immutable, `Send`, and `Sync`. One graph is
    reused for all batches of a query, from any thread.
-   **[P]** The graph exposes read access to its nodes, and to the type
    and cardinality of every value.

------------------------------------------------------------------------

## 5. Operators

**[D]** Operators have no implicit dtype conversion. Axes count from 0,
the slowest-varying one. "Float" is `Float32` or `Float64`.

  Operator                      Operands           Result
  ----------------------------- ------------------ -----------------------------
  `Scalar { dtype, value }`     none               Float constant of rank 0
  `MatMul`                      Float, Float       See 5.1
  `Unary`: `Exp`, `Sqrt`,       Float              Same shape
  `Reciprocal`
  `Binary`: `Add`, `Mul`        Float, Float       Broadcast shape
  `ReduceSum { axis }`          Float              `axis` has size 1
  `Softmax`                     Float              Same shape; along the last axis
  `Concat { axis }`             Any, same dtype    Joined along `axis`
  `Slice { axis, start, len }`  Any                `len` positions of `axis`
  `Reshape { dims }`            Any                Same elements in another shape
  `Transpose { permutation }`   Any                Axis `i` is operand axis
                                                   `permutation[i]`
  `Gather { axis }`             Any, `UInt32`      `axis` is replaced by the
                                                   axes of the indices
  `TopKValues { k }`            Float              `k` largest elements along
                                                   the last axis, largest first
  `TopKIndices { k }`           Float              Their positions, `UInt32`
  `Dequantize`                  `Int8`, `Q8_0`     The same elements as `Float32`

-   **[D]** "Any" is Float, `UInt32` or `Int8`. `MatMul` also accepts
    `Int8` as the right operand of `Float32`. `Q8_0` is accepted only by
    `Dequantize`, by `MatMul` as the right operand of `Float32`, and by
    `Gather`. `Gather` of `Q8_0` selects whole matrices (an axis before the
    last two) or columns (the last axis, by indices of rank 1). Otherwise it
    fails with `ShapeMismatch`, because rows would divide the blocks.

-   **[D]** Broadcasting aligns dimensions at the end. A missing dimension
    counts as 1, and a dimension of 1 is repeated.
-   **[D]** A mask is added to the operand of `Softmax`: 0 keeps an element
    and negative infinity removes it. If a mask removes all, the result is
    NaN.
-   **[D]** `Reshape` dimensions are a number, `Same(axis)` of the operand,
    or `Infer`, at most once. A graph thus works for operands of any size.
-   **[D]** Of equal elements, `TopKIndices` returns the first. NaN comes
    after all numbers. `argmax` is `TopKIndices` with `k == 1`.
-   **[D]** Inputs and results have at most 8 dimensions (`MAX_RANK`).
    Others fail with `UnsupportedRank`.
-   **[D]** An index that is out of range fails with `IndexOutOfRange`
    during execution.

**[D]** `GraphBuilder` checks everything that can be known without data and
infers the result type. DType is checked first, even if a shape is
unknown. If any operand shape is `Unknown`, so is the result shape, and
shapes are checked by `resolve`.

**[P]** The result is `Shared` if all operands are, and `PerRow`
otherwise. `Scalar` is `Shared`.

### 5.1 `MatMul`

  lhs shape         rhs shape         Result
  ----------------- ----------------- ---------------------------------
  `[n]`             `[n, m]`          `[m]`
  `[.., k, n]`      `[.., n, m]`      `[.., k, m]`; leading dimensions
                                      are broadcast
  Other ranks                         Error `UnsupportedRank`

**[D]** The error is also given if only the operand with the wrong rank has
a known shape. This is wider than the `matmul` API, which takes ranks
(1, 2) and (2, 2).

-------------------- ----------------- -------------------------------
  Fixed                Fixed             `infer_matmul` decides
  Fixed, rank 1 or 2   Unknown           `Unknown`
  Fixed, other rank    Unknown           Error `UnsupportedRank`
  Unknown              Fixed, rank 2     `Unknown`
  Unknown              Fixed, other rank Error `UnsupportedRank`
  Unknown              Unknown           `Unknown`

**[P]** The result is `Shared` if both operands are `Shared`, and
`PerRow` otherwise.

------------------------------------------------------------------------

## 6. Execution

The caller allocates the output, but with an `Unknown` input the output
shape is not known until data arrives. Execution therefore has two
steps:

``` text
Graph (once per query)
  |
  |  resolve(actual input descriptors)
  v
ResolvedGraph --> output descriptors --> caller allocates outputs
  |
  |  execute(input batches, outputs)
  v
one backend call per operator
```

``` rust
impl Graph {
    pub fn resolve(&self, inputs: &[TensorDescriptor])
        -> Result<ResolvedGraph<'_>, TensorError>;
}

impl ResolvedGraph<'_> {
    pub fn output_descriptors(&self) -> &[TensorDescriptor];
}

pub fn execute(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    outputs: &mut [TensorBatchOutput<'_>],
) -> Result<(), TensorError>;
```

### 6.1 `resolve`

-   **[P]** The number of descriptors must equal the number of inputs.
    Each must match its declared dtype and, if `Fixed`, its shape.
    Otherwise it fails with `InputMismatch`.
-   **[D]** It then computes the descriptor of every operator that the
    outputs depend on. Other operators are skipped, so a shape error in one of
    them is not reported. `GraphBuilder` still rejects errors that it
    can detect statically in any operator.
-   **[P]** Input checks cover all inputs, including unused ones, because
    inputs are bound by position.
-   **[P]** A resolved graph can be reused for every batch with the same
    input descriptors. If all inputs are `Fixed`, one `resolve` per
    query is enough.

### 6.2 `execute`

-   **[P]** Input count and descriptors must equal the resolved ones, or
    it fails with `InputMismatch`.
-   **[P]** A `Shared` input must have `is_constant == true`, or it fails
    with `InputMismatch`. A `PerRow` input may have either value, since
    a host can hold a constant column at run time.
-   **[P]** `rows` must be equal in all inputs and the output, or it
    fails with `RowCountMismatch`.
-   **[P]** Outputs must equal the resolved ones in number, dtype, and
    shape, or it fails with `OutputMismatch`.
-   **[P]** All checks of inputs and outputs, including their buffers,
    finish before any operator runs. Only `IndexOutOfRange` and
    `ResourceExhausted` can occur later.
-   **[P]** Every output holds `rows` tensors, even if its value is
    `Shared`.
-   **[D]** If one of these checks fails, the outputs are left unwritten.
    If an operator fails, their contents are unspecified. The caller
    discards the outputs and fails the query in both cases.
-   **[P]** `execute` follows the execution contract of `matmul`:
    synchronous, reentrant, and single-threaded.

### 6.3 Lowering

**[D]** Only operators that an output depends on are executed, the same
set that `resolve` covers, in node order.

**[R]** `Reshape` copies nothing, and neither does a `Slice` that is
contiguous in its operand, that is, of the first axis of one row. A `Gather` of whole matrices that only
`MatMul` reads, as its right operand, is not computed: `MatMul` uses the
matrices in place.

  Value                         Buffer            `rows` in the call
  ----------------------------- ----------------- ----------------------
  Graph output                  Caller's output   `rows`
  Intermediate, `PerRow`        Runtime scratch   `rows`
  Intermediate, `Shared`        Runtime scratch   1

**[P]** For an operator computed with `rows == 1`, its operands are
passed with `rows == 1` as well. When a later `PerRow` operator uses the
result, it is passed with `is_constant == true` and that operator's
`rows`. A shared computation thus runs once per batch.

**[P]** Scratch memory:

-   is aligned for its dtype and may start uninitialized
-   is read only after the operator that writes it has succeeded
-   is reused by later operators after its last use, and freed when
    `execute` returns
-   is allocated fallibly; failure gives `ResourceExhausted`

**[P]** If `rows` is 0, all checks are made and no operator needs to
run.

### 6.4 Variable shapes

**[D]** `resolve` and `execute` handle one set of input shapes. Grouping
rows by shape happens above them, with one `resolve` per group. Grouping
is not part of this version.

------------------------------------------------------------------------

## 7. Text form

**[D]** A graph can be written as text and read back, so that a host can
store it as data. `Graph` implements `Display` and `FromStr`. The text is
an S-expression:

``` lisp
(graph
  (shared weights Float32 (3 2))
  (shared bias Float32 (2))
  (per_row features Float32)
  (let* ((scores (add (matmul features weights) bias)))
    (output (softmax scores)
            (top_k_indices scores 1))))
```

-   **[D]** `(shared name dtype shape)` and `(per_row name dtype shape)`
    declare the inputs, in the order of binding. The shape is a list of
    dimensions. Without it, it is `Unknown`.
-   **[D]** `(let* ((name value) ...) (output value ...))` names values. A
    value can use the names before it. Without names, `(output value ...)`
    is enough.
-   **[D]** A value is a name or an operator with its operands and then its
    parameters. An operand of `add` or `mul` can also be a number, which
    becomes a `Scalar` with the dtype of the other operand.
-   **[P]** A name starts with a letter or `_`, is not a number, and is
    defined once.
-   **[P]** Operators can be nested 100 deep. `;` starts a comment.
-   **[P]** `Display` names every operator and declares the inputs first.

  Expression
  ----------------------------------------- ---------------------------------
  `(scalar dtype number)`
  `(matmul a b)`, `(add a b)`, `(mul a b)`
  `(exp a)`, `(sqrt a)`, `(reciprocal a)`,
  `(softmax a)`, `(dequantize a)`
  `(reduce_sum a axis)`
  `(concat a b axis)`
  `(slice a axis start len)`
  `(reshape a dim ...)`                     A number, `(size axis)` for
                                            `Same`, or `_` for `Infer`
  `(transpose a axis ...)`
  `(gather a indices axis)`
  `(top_k_values a k)`,
  `(top_k_indices a k)`

**[D]** Reading makes the checks of `GraphBuilder`. The error message names
the line. Text that is not in this format fails with `InvalidGraph`.

------------------------------------------------------------------------

## 8. Errors

Three codes are added to the Tensor Core Semantics Specification:

  Code   Name              Meaning
  ------ ----------------- ---------------------------------------------
  11     `InvalidGraph`    Invalid value id, or an input used as output
  12     `InputMismatch`   Bound inputs do not match the graph's inputs
  13     `IndexOutOfRange` An index of `Gather` is not below the axis size

------------------------------------------------------------------------

## 9. Out of scope

-   General graph rewriting and operator fusion
-   Partly known or symbolic shapes
-   Distributed IR

------------------------------------------------------------------------

## 10. Example

``` rust
let mut builder = GraphBuilder::new();
let features = builder.input(
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Fixed(vec![768]),
    },
    Cardinality::PerRow,
);
let weights = builder.input(
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Fixed(vec![768, 256]),
    },
    Cardinality::Shared,
);
let prediction = builder.matmul(features, weights)?;
let graph = builder.finish([prediction])?; // output: Fixed([256]), PerRow
```

------------------------------------------------------------------------

## 11. Acceptance

The implementation is complete when tests show, for `Float32` and
`Float64`:

1.  Every row of the section 5.1 table, and `DTypeMismatch` with an
    unknown shape.
2.  The section 10 graph gives bit-identical results to calling `matmul`
    directly with the same batches.
3.  The same graph with `Unknown` inputs, resolved with two different
    sets of shapes.
4.  `(a × b) × c` with `a` per row and `b`, `c` shared.
5.  `a × (b × c)` with `a` per row and `b`, `c` shared, so that a shared
    intermediate is used by a per-row operator with several rows.
6.  An output whose value is `Shared`, with several rows.
7.  A `PerRow` input bound with `is_constant == true`.
8.  Zero rows.
9.  An unused operator does not affect the result, even if its actual
    input shapes are incompatible.
10. `InvalidGraph`, `InputMismatch`, and `RowCountMismatch` for each rule
    above, with the output left unwritten.
11. One graph executed from several threads.
12. Every operator of section 5 gives the results of NumPy, with constant
    and per-row operands (`tensor-engine-runtime/tests/numpy`).
13. A complete language model, `tensor-engine-runtime/examples/granite`, generates
    the tokens of the NumPy reference implementation, from Rust and from C
    (`tensor-engine/examples/granite.c`).
14. The text form of every operator gives the same graph again.

These commands must pass without warnings:

``` bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo +nightly miri test --workspace
```
