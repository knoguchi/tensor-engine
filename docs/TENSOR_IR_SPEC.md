# Tensor IR Specification v0.1

**Status:** Approved for implementation\
**Date:** 2026-12-23\
**Scope:** The first Tensor IR: inputs, `MatMul`, validation, and
execution through the existing `matmul` API.\
**Related:** `tensor_core_semantics_specification_v0.1.md` (operator
semantics, batches, memory contract, error codes)

Marks: **[D]** decided, **[P]** proposed, **[R]** replaceable
implementation choice.

------------------------------------------------------------------------

## 1. Role

**[D]** Tensor IR is the contract between a database adapter and the
Tensor Engine. An adapter builds a graph from SQL; the engine validates
and executes it.

**[D]** The IR describes computation only. It contains no:

-   tensor data, memory addresses, or buffer sizes
-   CPU, device, or node information
-   batch size or row count
-   NULL handling, which belongs to the adapter

**[D]** Operators have per-row semantics. Batching happens at execution.

------------------------------------------------------------------------

## 2. Crates

  Crate                Contents                       Depends on
  -------------------- ------------------------------ ----------------------
  `tensor-ir`          Types, graph, builder,         `tensor-core`
                       static checks, `resolve`
  `tensor-runtime`     `execute`                      `tensor-core`,
                                                      `tensor-ir`,
                                                      `tensor-backend-cpu`

**[D]** `tensor-ir` must not depend on a backend.

**[R]** `tensor-runtime` calls `tensor_backend_cpu::matmul` directly. A
backend trait is introduced together with the second backend.

**[D]** The existing `matmul` and `validate_matmul` APIs do not change.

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
}

impl GraphBuilder {
    pub fn new() -> Self;
    pub fn input(&mut self, ty: TensorType, cardinality: Cardinality)
        -> ValueId;
    pub fn matmul(&mut self, lhs: ValueId, rhs: ValueId)
        -> Result<ValueId, TensorError>;
    pub fn finish(self, output: ValueId) -> Result<Graph, TensorError>;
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
-   **[P]** A graph has exactly one output, and it must be an operator
    result. An `Input` as output fails with `InvalidGraph`.
-   **[P]** A `ValueId` outside the graph fails with `InvalidGraph`.
-   **[P]** `Graph` is immutable, `Send`, and `Sync`. One graph is
    reused for all batches of a query, from any thread.
-   **[P]** The graph exposes read access to its nodes, and to the type
    and cardinality of every value.

------------------------------------------------------------------------

## 5. Static validation

**[D]** `GraphBuilder::matmul` checks everything that can be known
without data and infers the result type.

DType is checked first: different dtypes fail with `DTypeMismatch`, even
if a shape is unknown. Then:

  lhs shape            rhs shape         Result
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
ResolvedGraph --> output descriptor --> caller allocates output
  |
  |  execute(input batches, output)
  v
matmul() per operator
```

``` rust
impl Graph {
    pub fn resolve(&self, inputs: &[TensorDescriptor])
        -> Result<ResolvedGraph<'_>, TensorError>;
}

impl ResolvedGraph<'_> {
    pub fn output_descriptor(&self) -> &TensorDescriptor;
}

pub fn execute(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError>;
```

### 6.1 `resolve`

-   **[P]** The number of descriptors must equal the number of inputs.
    Each must match its declared dtype and, if `Fixed`, its shape.
    Otherwise it fails with `InputMismatch`.
-   **[D]** It then computes the descriptor of every operator that the
    output depends on, using `infer_matmul`, whose errors are returned
    unchanged. Other operators are skipped, so a shape error in one of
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
-   **[P]** All `InputMismatch` and `RowCountMismatch` checks finish
    before any operator runs. Other checks are made by `matmul` for each
    operator.
-   **[P]** The output holds `rows` tensors, even if its value is
    `Shared`.
-   **[D]** If any check fails, the output is left unwritten. This
    includes the checks made by `matmul`. If an operator fails after its
    checks, the output contents are unspecified. The caller discards the
    output and fails the query in both cases.
-   **[P]** `execute` follows the execution contract of `matmul`:
    synchronous, reentrant, and single-threaded.

### 6.3 Lowering

**[D]** Only operators that the output depends on are executed, the same
set that `resolve` covers. Each becomes one `matmul` call, in node order.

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
-   is read only after the `matmul` that writes it has succeeded
-   is freed before `execute` returns
-   is allocated fallibly; failure gives `ResourceExhausted`

**[P]** If `rows` is 0, all checks are made and no operator needs to
run.

### 6.4 Variable shapes

**[D]** `resolve` and `execute` handle one set of input shapes. Grouping
rows by shape happens above them, with one `resolve` per group. Grouping
is not part of this version.

------------------------------------------------------------------------

## 7. Errors

Two codes are added to the Tensor Core Semantics Specification:

  Code   Name              Meaning
  ------ ----------------- ---------------------------------------------
  11     `InvalidGraph`    Invalid value id, or an input used as output
  12     `InputMismatch`   Bound inputs do not match the graph's inputs

------------------------------------------------------------------------

## 8. Out of scope

-   Operators other than `MatMul`. Their semantics come first.
-   Graph rewriting and operator fusion
-   Partly known or symbolic shapes
-   Multiple outputs
-   Distributed IR and serialization
-   C ABI for graphs

------------------------------------------------------------------------

## 9. Example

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
let graph = builder.finish(prediction)?; // output: Fixed([256]), PerRow
```

------------------------------------------------------------------------

## 10. Acceptance

The implementation is complete when tests show, for `Float32` and
`Float64`:

1.  Every row of the section 5 table, and `DTypeMismatch` with an
    unknown shape.
2.  The section 9 graph gives bit-identical results to calling `matmul`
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

These commands must pass without warnings:

``` bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo +nightly miri test --workspace
```
