# Tensor Engine / Tensor SQL

## Architecture Specification v0.1

**Status:** Draft\
**Date:** 2026-12-23\
**Purpose:** Establish the project vision, architectural boundaries, and
initial design principles before implementation.

------------------------------------------------------------------------

## 1. Vision

Build a database-native tensor computation system in which SQL is the
declarative interface and a reusable Rust-based Tensor Execution Engine
performs tensor computation.

The system is not intended to be merely a ClickHouse matrix extension or
a reimplementation of PyTorch. Its defining goal is to integrate tensor
data, tensor execution, relational processing, and eventually
distributed tensor computation into database systems.

> A database-native, distributed tensor computation engine with SQL as
> its declarative interface.

### 1.1 Guiding principle

**Single-node First, Distributed by Design.**

The first implementation may execute on one machine, but its logical
data model, execution model, metadata, and component boundaries must not
prevent future multi-node execution.

### 1.2 First target workload

The first workload is machine-learning inference expressed as a feature
vector multiplied by a weight matrix, inside an ordinary SQL query:

``` sql
SELECT
    id,
    matmul(
        features,
        (SELECT w FROM model_weights WHERE name = 'v1')
    ) AS prediction
FROM inference_data;
```

It validates relational filtering, Tensor Column reads, batched tensor
execution, and returning results to SQL in one execution plan. It is the
first validation target, not a restriction of the Tensor Engine to
machine learning. Embedding similarity follows; very large matrix
multiplication is deferred to the distributed execution work.

------------------------------------------------------------------------

## 2. Project Separation

The project has two principal deliverables.

### 2.1 Tensor Engine

A database-independent Rust library providing:

-   Tensor data model and type system
-   Tensor intermediate representation (Tensor IR)
-   Tensor graph transformations and optimization
-   Tensor execution runtime
-   Storage abstractions and tensor metadata
-   CPU and, later, GPU execution backends
-   Distributed execution abstractions and, later, distributed runtime
-   Stable integration interfaces for host applications

The Tensor Engine must not depend on ClickHouse-specific column types,
PostgreSQL internals, SQL parsers, or a particular database catalog.

### 2.2 Tensor SQL

A language specification and database integration layer providing:

-   SQL-visible Tensor types and expressions
-   Tensor-specific DDL where appropriate
-   Query planner integration
-   Translation from database query plans into Tensor IR
-   Database-specific adapters
-   Integration of relational and tensor execution

ClickHouse is the first integration target, not the definition of the
Tensor Engine. The ClickHouse integration is intended for upstream
inclusion, not for a permanently maintained fork.

Future integrations may include PostgreSQL, DuckDB, and other database
systems.

------------------------------------------------------------------------

## 3. Core Design Principles

### 3.1 Tensor is a first-class data type

Tensor is a single logical type system covering all ranks:

-   Rank 0: scalar tensor
-   Rank 1: vector
-   Rank 2: matrix
-   Rank 3 and above: higher-rank tensor

The logical type includes at least:

-   Dtype
-   Rank
-   Shape

Every tensor value has a shape. A column type may optionally fix it:

-   `Tensor(Float32)`: variable shape. Values of different shapes may
    inhabit the same column, subject to operation-specific shape checks.
-   `Tensor(Float32, [768])`: fixed shape. Every value in the column has
    the declared shape.

A fixed shape is a type constraint, not an optimization hint. Shape
mismatches must be detected on INSERT and when checking operations.

The first implementation supports `Float32` and `Float64`. `Int32` and
`Int64` follow once their overflow rules are defined. The type system
should be extensible.

The relationship between SQL scalar types and rank-0 tensors remains to
be specified. They should not be conflated accidentally.

### 3.2 Tensor is a first-class data object

The system should support two ways of representing tensor data while
retaining one logical Tensor model.

**Tensor Column**

A tensor value stored in a regular relational table column. Each row may
contain one tensor value.

Example:

``` sql
CREATE TABLE samples
(
    id UInt64,
    features Tensor(Float32),
    label UInt32
)
ENGINE = MergeTree
ORDER BY id;
```

**Tensor Object**

A named, independently managed tensor object that can be persistent and
reused by multiple queries. It is suitable for very large tensors that
need independent storage, tiling, placement, or lifecycle management.

Illustrative syntax (proposed extension, not existing ClickHouse
syntax):

``` sql
CREATE TENSOR A
AS SELECT ...;

SELECT matmul(A, B);

DROP TENSOR A;
```

The two forms should share the same logical tensor type system and
execution semantics. Their storage and lifecycle management may differ.

A Tensor Object is not a ClickHouse table engine. Avoid overloading
ClickHouse's existing `ENGINE` concept.

**Tensor Object versioning**

Tensor Objects are immutable and versioned. An update creates a new
version; it never overwrites existing data. The logical name refers to
the current version.

-   **Version pinning:** a query uses the same version throughout its
    execution, including retries.
-   **Atomic publication:** the logical name switches to a new version
    only after its data is completely written and validated. Writing data
    and switching the name are separate operations.
-   **Content integrity:** each version carries a checksum or content
    hash.
-   **Garbage collection:** an old version is reclaimed only once it is
    confirmed to be unreferenced.

Tensor Columns do not follow this model. Their updates, deletes, and
visibility follow the host database's own transaction model.

### 3.3 Tensor has a dedicated execution engine

SQL remains the user-facing declarative interface.

The database parser, semantic analysis, and query planner recognize
tensor types and tensor expressions. The planner passes tensor work to
the Tensor Execution Engine through a well-defined integration boundary.

The intended conceptual flow is:

``` text
SQL
 |
 v
Parser / Semantic Analysis
 |
 v
Database Query Planner / Optimizer
 |                         |
 | Relational operators    | Tensor operators
 |                         v
 |                      Tensor IR
 |                         |
 +-------------------------+
                           |
                           v
                 Tensor Execution Engine
                           |
             +-------------+-------------+
             |             |             |
           CPU           GPU       Distributed
```

The database remains responsible for SQL semantics and relational
planning. The Tensor Engine is responsible for tensor computation and
its execution.

### 3.4 Separate logical tensors from physical representation

The logical Tensor type must not prescribe one physical storage format.

Potential physical representations include:

-   Dense
-   Sparse (including CSR/CSC and block-sparse variants)
-   Tiled
-   Device-resident
-   Distributed

The initial implementation can prioritize dense tensors. The
architecture should leave room for other representations without
changing SQL-level tensor identity or semantics.

### 3.5 Backend-independent execution

The Tensor IR and execution model should not be tied to a specific
processor or numerical library.

Potential execution backends:

-   Native CPU
-   GPU
-   Distributed execution
-   Optional integration with established numerical libraries

The project should not reimplement every low-level numerical kernel
merely for the sake of owning the implementation. Existing libraries
such as BLAS or LibTorch may be evaluated as implementation backends.
They must not define the Tensor SQL type system, storage model, database
integration, or distributed execution architecture.

### 3.6 Relational and tensor execution must compose

Tensor expressions should be usable inside ordinary SQL queries and
combined with filtering, projection, joins, grouping, and aggregation
where their semantics are defined.

The system should avoid forcing users to export relational data into an
external tensor framework for ordinary workflows.

The planner and execution engine must support batching from the first
implementation. They should eventually also support avoiding unnecessary
intermediate tensors, operator fusion, and efficient movement between
relational and tensor representations.

**Batching is physical, not semantic.** Tensor expressions in SQL are
defined per row. Batching rows is an internal optimization of the Tensor
Execution Engine and is not exposed as a SQL operator.

For `matmul(features, weights)` with a common weight matrix, `k` rows of
shape `[n]` may be executed as one `[k, n]` × `[n, m]` multiplication,
whose rows are the per-row results.

-   Fixed-shape columns can take a path that treats a block as one
    contiguous matrix.
-   Variable-shape columns can be grouped by shape at execution time.
-   A tensor operand that is constant across rows, such as a scalar
    subquery result, should be loaded once and reused.

Consequently, Tensor IR operators keep per-row semantics, while the
execution API and kernels must accept batched inputs. The engine must
not require one call per row.

### 3.7 Distributed execution is an architectural requirement

Distributed support is part of the initial architecture, even if it is
not part of the first implementation milestone.

A tensor should be capable of appearing as one logical object while its
physical tiles are stored and computed across multiple nodes.

The architecture should account for:

-   Global tensor identity and metadata
-   Tensor partitioning
-   Tile placement
-   Replication
-   Distributed scheduling
-   Inter-node communication
-   Failure and retry semantics
-   Coordination integration with a host database or an independent
    coordinator

The Tensor Engine must not hard-code a dependency on ClickHouse Keeper
or any one database's coordination service. A coordinator abstraction
should allow database-specific integrations.

Potential partitioning strategies include one-dimensional partitioning,
two-dimensional tiling, block-cyclic distribution, and replication. The
appropriate strategy may depend on the operation and hardware topology.

For matrix multiplication, algorithms such as SUMMA are candidates for
future distributed execution.

------------------------------------------------------------------------

## 4. Proposed Architecture Components

The following is a conceptual Rust workspace layout. It is not yet a
final crate/API commitment.

``` text
tensor-engine/
|
+-- tensor-engine-core/
|   +-- Tensor, DType, Shape
|   +-- Tensor metadata and errors
|
+-- tensor-engine-ir/
|   +-- Tensor operators
|   +-- Computation graph
|   +-- IR transformations
|
+-- tensor-engine-optimizer/
|   +-- Graph and operator optimization
|   +-- Fusion
|   +-- Memory planning
|
+-- tensor-engine-storage/
|   +-- Logical storage interfaces
|   +-- Dense / tiled / sparse representations
|   +-- Tensor object metadata
|
+-- tensor-engine-runtime/
|   +-- Local execution
|   +-- Distributed execution interfaces
|
+-- tensor-engine-scheduler/
|   +-- Local scheduling
|   +-- Distributed task scheduling
|
+-- tensor-engine-communication/
|   +-- Inter-node transport abstractions
|
+-- tensor-engine-cpu/
+-- tensor-engine-gpu/
|
+-- tensor-engine/
    +-- Public Rust API
    +-- C ABI / FFI boundary
```

The workspace may be consolidated or split differently after
prototyping. Crate boundaries should follow stable responsibilities
rather than being created mechanically from this diagram.

------------------------------------------------------------------------

## 5. Database Integration

### 5.1 Adapter model

Each database integration should provide a relatively thin adapter
responsible for translating between the database's internal
representations and the Tensor Engine's public interfaces.

For example:

``` text
ClickHouse columns
       |
       v
ClickHouse Tensor Adapter
       |
       v
Tensor buffers / views
       |
       v
Tensor Execution Engine
       |
       v
Tensor result
       |
       v
ClickHouse columns
```

Equivalent adapters can be written for other database systems.

### 5.2 Language boundary

ClickHouse is implemented in C++, while the proposed engine is written
in Rust. A C-compatible ABI is a reasonable initial interoperability
boundary.

The public FFI must define:

-   Tensor descriptors
-   Buffer ownership and lifetime
-   Shape and dtype representation
-   Error reporting
-   Thread-safety expectations
-   Cancellation behavior
-   ABI versioning

Avoid exposing Rust-specific layout or ownership assumptions across the
ABI.

### 5.3 Memory interoperability

The adapter should avoid unnecessary copies where safe and practical.

The design must explicitly account for:

-   Ownership and lifetime
-   Buffer alignment
-   Contiguity and strides
-   Host versus device memory
-   Pinned memory where relevant
-   Asynchronous execution and synchronization

Zero-copy should be an optimization opportunity, not an assumption that
constrains the entire architecture. A fixed column shape is one of the
conditions that enable it, not a guarantee: physical layout, strides,
alignment, and memory ownership also matter.

------------------------------------------------------------------------

## 6. Tensor SQL Language Direction

The SQL surface should feel natural to SQL users while providing
tensor-native semantics.

Tensor SQL defines named functions as the canonical representation of
tensor operations. Symbolic operators such as `@` are optional syntactic
sugar and must lower to the same canonical Tensor IR operations.

SQL function names and Tensor IR operator names are independent. For
example, `matmul(A, B)` and `A @ B` both lower to the `MatMul` IR
operator.

Proposed initial functions:

  Function                Meaning                       Operator form
  ----------------------- ----------------------------- ---------------
  `matmul(A, B)`          Matrix multiplication         `A @ B`
  `add(A, B)`             Element-wise addition         `A + B`
  `subtract(A, B)`        Element-wise subtraction      `A - B`
  `multiply(A, B)`        Element-wise multiplication   `A * B`
  `transpose(A)`          Transposition                 None
  `reshape(A, shape)`     Shape change                  None
  `reduce_sum(A, axis)`   Sum along an axis             None

An adapter may map these functions to the host database's existing names
and conventions. In ClickHouse, `+`, `-`, and `*` already resolve to the
functions `plus`, `minus`, and `multiply`, so tensor support extends
those functions to the Tensor type without changing the grammar.

`@` requires a grammar change in ClickHouse. The first implementation
provides only `matmul()`; `@` can be added later.

The initial semantics of `matmul` are:

  Left       Right      Result
  ---------- ---------- ----------
  `[n]`      `[n, m]`   `[m]`
  `[k, n]`   `[n, m]`   `[k, m]`

Other rank combinations are not yet defined.

A scalar subquery may supply a tensor operand. As with ordinary scalar
subqueries, returning more than one row is an error.

Broadcasting is excluded from the initial semantics unless explicitly
adopted later. Shape compatibility must be checked according to each
operation's rules.

Dtype, NULL, error, and batch execution rules are defined in
`tensor_core_semantics_specification_v0.1.md`. Operator precedence and
scalar interaction remain to be specified.

Tensor Object DDL is a proposed language extension. It must be checked
against the host database's existing grammar and reserved keywords. In
ClickHouse, `ENGINE` already has a specific table-definition role and
should not be reused to mean Tensor Object storage.

------------------------------------------------------------------------

## 7. Important Open Design Questions

These are deliberately unresolved. They should be settled through
explicit design decisions rather than accidental implementation
behavior.

### 7.1 Type and semantics

1.  Are rank-0 tensors distinct from SQL scalar values?
2.  What are the overflow and accumulation rules for integer dtypes?
3.  What are the semantics of `matmul` for rank combinations other than
    rank-1 × rank-2 and rank-2 × rank-2?
4.  How does the ClickHouse Tensor type support NULL values?

### 7.2 Storage and lifecycle

1.  What is the DDL for creating a new Tensor Object version?
2.  How does publishing a Tensor Object version interact with host
    database transactions?
3.  Can a Tensor Column value reference externally stored tensor
    buffers?
4.  When should data be copied, streamed, materialized, or referenced?
5.  How are tensor metadata, tile metadata, and tensor payloads
    persisted?
6.  Should identical tensor data be deduplicated by content addressing?

### 7.3 Execution and planning

1.  Which optimizations belong in the database planner and which belong
    in the Tensor optimizer?
2.  What is the grouping API for variable-shape columns?
3.  How are cancellation, errors, and resource limits propagated?
4.  How are CPU/GPU execution decisions made?

### 7.4 Distributed execution

1.  What is the global tensor metadata model?
2.  Which partitioning strategies are supported initially?
3.  How are nodes discovered and tasks coordinated?
4.  Which communication protocol and transport are appropriate?
5.  How are retries, node failures, and partial results handled?
6.  How are replicas distinguished from compute partitions?

### 7.5 Ecosystem and implementation

1.  Which numerical libraries should be used as optional backends?
2.  What public Rust API and C ABI stability guarantees are needed?
3.  Which database should follow ClickHouse as the second integration?
4.  What is the minimal conformance suite shared by all adapters?

------------------------------------------------------------------------

## 8. Suggested Development Strategy

The architecture should be designed for the long-term target, while
implementation proceeds in coherent increments.

### Stage 1 --- Core model and local execution

-   Implement `matmul` as defined in the Tensor Core Semantics
    Specification.
-   Implement dense CPU execution with batched inputs.
-   Establish correctness tests and numerical behavior.
-   Keep the public API independent of ClickHouse.

### Stage 2 --- ClickHouse integration

-   Implement Tensor as a regular column type, with fixed and variable
    shapes.
-   Implement the first Tensor IR as defined in `TENSOR_IR_SPEC.md`.
-   Integrate Tensor expressions into SQL planning and execution.
-   Implement the first Tensor SQL operators.
-   Demonstrate the first target workload (section 1.2), with weights
    stored in a Tensor Column of an ordinary table.

### Stage 3 --- Tensor Objects and storage

-   Define Tensor Object catalog and lifecycle.
-   Implement persistent storage and metadata.
-   Support tiled storage where justified.
-   Define interactions between Tensor Objects and Tensor Columns.

### Stage 4 --- Execution optimization and accelerators

-   Add graph optimization and operator fusion.
-   Improve memory planning and batching.
-   Add GPU backend support.
-   Evaluate BLAS, LibTorch, and other numerical libraries as backends
    rather than architectural dependencies.

### Stage 5 --- Distributed execution

-   Implement partition metadata and placement.
-   Add distributed scheduling and communication.
-   Implement distributed tensor operations, beginning with a carefully
    selected workload such as tiled matrix multiplication.
-   Integrate with database cluster coordination through an abstraction.

### Stage 6 --- Additional database adapters

-   Evaluate PostgreSQL and DuckDB.
-   Reuse the same Tensor Engine and conformance tests.
-   Keep database-specific logic in adapters.

This sequence is a planning proposal, not a requirement that every stage
be completed before work on the next begins.

------------------------------------------------------------------------

## 9. Non-Goals for the Initial Core

The initial project should not attempt to become all of the following at
once:

-   A complete deep-learning framework
-   An autograd system
-   A neural-network training framework
-   A replacement for every feature in PyTorch
-   A general-purpose distributed cluster manager
-   A mandatory reimplementation of BLAS, CUDA, or other mature
    numerical kernels

The focus is the tensor data model, database integration, tensor
execution, and a credible path to distributed computation.

------------------------------------------------------------------------

## 10. Current Architectural Decisions

The following decisions reflect the direction agreed so far:

1.  The project is called **Tensor Engine** for the reusable computation
    library and **Tensor SQL** for the SQL language and database
    integration.
2.  Tensor is a first-class type spanning all ranks.
3.  Tensor values can be stored in ordinary relational columns.
4.  Independently managed, persistent Tensor Objects are also supported.
5.  Tensor Columns and Tensor Objects share one logical Tensor model and
    execution system.
6.  SQL remains the declarative user interface.
7.  The database planner recognizes tensor operations and delegates
    tensor execution to the Tensor Execution Engine.
8.  Tensor IR separates SQL/database planning from backend execution.
9.  The Tensor Engine is an independent Rust library.
10. Database integrations use adapters; ClickHouse is the first target,
    not the only target.
11. CPU/GPU backends are abstracted from the logical tensor model.
12. Distributed execution is part of the architecture from the
    beginning, even if implemented later.
13. The design follows **Single-node First, Distributed by Design**.
14. Existing numerical libraries may be used as backends, but they do
    not define the project's architecture.
15. The first target workload is feature vector × weight matrix
    inference.
16. Tensor expressions in SQL have per-row semantics; batching is an
    internal physical optimization of the engine.
17. `matmul` initially supports rank-1 × rank-2 and rank-2 × rank-2.
18. Tensor Columns may have a fixed or variable shape. A fixed shape is a
    type constraint.
19. Until Tensor Objects exist, weights are stored in Tensor Columns of
    ordinary tables.
20. Tensor Objects are immutable and versioned. Updates create new
    versions, the logical name switches atomically, and queries pin the
    version they use.
21. The ClickHouse integration targets upstream inclusion.
22. Named functions are the canonical form of tensor operations. Symbolic
    operators are optional sugar that lowers to the same Tensor IR.
23. The first ClickHouse implementation provides `matmul()` without `@`.
24. The logical tensor descriptor is dtype and shape only. Strides,
    layout, alignment, and device are physical.
25. There is no implicit dtype conversion. Stage 1 supports `Float32` and
    `Float64`.
26. Tensor elements cannot be NULL. A NULL tensor operand gives a NULL
    result.
27. Shape mismatch, dtype mismatch, and invalid tensor data fail the
    whole query.
28. The execution API takes batches of one common shape with a row count
    and a constant marker. Views do not transfer ownership, and the
    caller allocates the output.
29. The first Tensor IR has inputs and `MatMul` only, connected by value
    ids. It holds no data, physical placement, or NULL handling.
30. IR shapes are either unknown or fixed. Whether an input is shared by
    all rows is an attribute of the input.
31. Validation has two stages: static checks when the graph is built, and
    runtime checks against actual tensors.
32. The C ABI executes `matmul` and whole models. A host passes a graph as
    text and cannot build or inspect one. The caller resolves the output
    types and sizes, allocates the outputs, and then executes.

------------------------------------------------------------------------

## 11. Tensor Core Semantics Specification

`tensor_core_semantics_specification_v0.1.md` defines the type, API
contract, and error codes for Stage 1. It marks each rule as decided,
proposed, or replaceable, and lists the open questions. Its scope grows
with later stages, including Tensor Column values and Tensor Object
identity and lifecycle.

The purpose is to prevent early implementation details from silently
becoming language or architecture semantics.
