# Tensor Core Semantics Specification v0.1

**Status:** Draft\
**Date:** 2026-12-23\
**Scope:** Stage 1 (dense CPU `matmul`) and the contract it exposes to
database adapters.\
**Parent:** `tensor_engine_tensor_sql_architecture_v0.1.md`

Each rule carries one of these marks:

-   **[D]** Decided.
-   **[P]** Proposed; awaiting validation.
-   **[R]** Replaceable implementation choice; not part of the semantics.

Open questions are listed in section 10.

------------------------------------------------------------------------

## 1. Logical tensor

**[D]** A logical tensor is defined by its dtype, its shape, and its
element values. Its identity does not depend on physical placement.

``` rust
pub struct TensorDescriptor {
    pub dtype: DType,
    pub shape: Vec<usize>,
}
```

-   **[D]** Strides, layout, alignment, and device are physical
    properties. They are never visible in SQL.
-   **[D]** Rank is `shape.len()`.
-   **[P]** A dimension may be 0. Such a tensor has no elements and is
    valid.
-   **[P]** The element count and byte size must fit in `usize`.
    Otherwise the operation fails with `SizeOverflow`.

------------------------------------------------------------------------

## 2. DType

``` rust
#[repr(u32)]
pub enum DType {
    Float32 = 1,
    Float64 = 2,
    UInt32 = 3,
    Q8_0 = 4,
    Int8 = 5,
}
```

**[D]** `matmul` supports `Float32` and `Float64`. `UInt32` holds positions
along an axis, such as token ids, and has no arithmetic: `matmul` fails
with `UnsupportedDType`. Integer arithmetic is added in a later stage,
after its overflow rules are defined.

**[D]** There is no implicit conversion:

  Left      Right     Result
  --------- --------- ---------------------
  Float32   Float32   Float32
  Float32   Int8      Float32
  Float32   Q8_0      Float32
  Float64   Float64   Float64
  Float32   Float64   Error `DTypeMismatch`
  Float64   Float32   Error `DTypeMismatch`
  Float64   Int8      Error `DTypeMismatch`
  Float64   Q8_0      Error `DTypeMismatch`

**[D]** `Int8` holds 8-bit weights. They are plain numbers: a scale is a
tensor of its own, which the graph multiplies the product by.

**[D]** `Q8_0` holds matrices of 8-bit numbers in the format of llama.cpp.
Every 32 elements of a column are a block of 34 bytes: a little-endian
half precision `scale` and 32 `i8`. An element is `scale` times its `i8`.

-   The columns of a matrix are contiguous: `Q8_0` is column-major, unlike
    all other types. Shapes are the same as for other types, so
    `[1024, 512]` has 512 columns of 32 blocks.
-   The rank is at least 2, and the number of rows is a multiple of 32.
-   The data has no alignment.
-   `matmul` accepts it as the right operand.

**[D]** The product of `Float32` and `Int8` or `Q8_0` is computed with
8-bit integers, as in llama.cpp. Every 32 elements of a row of the left
operand, starting with the first, are a block. The last block may be
shorter. `matmul` replaces each element `x` of a block by
`scale * round(x / scale)`, where `scale` is the largest absolute value of
the block divided by 127. The products are then those of the rounded
elements.

-   An error of an element is at most half a `scale`.
-   If a block has an infinity or NaN, the results of its row are NaN.
-   The result for a row does not depend on the other rows.

------------------------------------------------------------------------

## 3. `matmul`

### 3.1 Shapes

**[D]** The operation is defined per row:

  Left       Right      Result
  ---------- ---------- ----------
  `[n]`      `[n, m]`   `[m]`
  `[k, n]`   `[n, m]`   `[k, m]`

Any other rank combination fails with `UnsupportedRank`. A differing `n`
fails with `ShapeMismatch`. There is no broadcasting.

**[P]** If `n` is 0, every result element is `+0.0`.

### 3.2 Numerical behavior

-   **[D]** Result dtype and accumulation dtype are separate concepts. In
    Stage 1 the accumulation dtype equals the result dtype.
-   **[P]** NaN and infinity follow IEEE 754 and are not errors. Overflow
    produces infinity. A kernel must not skip a multiplication because
    one operand is zero, since that would hide NaN and infinity.
-   **[P]** Summation order and use of fused multiply-add are
    unspecified. Results may therefore differ in the last bits between
    backends, and between batch sizes on the same backend.
-   **[P]** Without overflow or underflow, each result element must
    satisfy the following bound, where `u` is the unit roundoff of the
    accumulation dtype and `n * u < 1`:

``` text
|computed - exact| <= g * sum(|a_i| * |b_i|)
g = n * u / (1 - n * u)
```

------------------------------------------------------------------------

## 4. NULL

**[D]** Tensor elements cannot be NULL. A whole tensor value can be:

``` text
matmul(NULL, weights)  = NULL
matmul(features, NULL) = NULL
```

**[P]** The Tensor Engine has no concept of NULL. The adapter owns it:

-   The adapter computes the result null map as the logical OR of the
    input null maps.
-   If a constant operand is NULL, every result is NULL and the adapter
    does not call the engine.
-   For fixed-shape columns, a NULL row may stay in the batch if its
    slot contains initialized memory. Its result is computed and then
    masked.
-   A row that has no slot of the common shape must be left out of the
    batch.

**[P]** A scalar subquery that returns no rows yields NULL where the host
database defines it so. A misspelled model name then produces NULL
predictions, not an error.

------------------------------------------------------------------------

## 5. Error semantics

**[D]** Shape mismatch, dtype mismatch, and invalid tensor data fail the
whole query. A query must not succeed after such an error is found in
any batch.

**[D]** Errors are detected at the earliest possible point:

  Phase     Detects
  --------- -----------------------------------------------------------
  Planner   DType, rank, and shape errors known from column types
  Runtime   Shape errors in variable-shape columns; invalid buffers

**[P]** "Invalid tensor data" means structural errors, such as a buffer
length that does not match the shape. NaN and infinity are valid data.

### 5.1 Error codes

**[P]** Codes are stable once released and are never renumbered.

  Code   Name                 Meaning
  ------ -------------------- ------------------------------------------
  0      `Ok`                 Success (C ABI only)
  1      `UnsupportedDType`   Unknown or unimplemented dtype
  2      `DTypeMismatch`      Input dtypes differ
  3      `UnsupportedRank`    Rank combination not defined
  4      `ShapeMismatch`      Input shapes are incompatible
  5      `OutputMismatch`     Output dtype or shape is not the result's
  6      `RowCountMismatch`   `rows` differs between batches
  7      `SizeOverflow`       A size does not fit in `usize`
  8      `InvalidBuffer`      Wrong length, alignment, or null pointer
  9      `ResourceExhausted`  Scratch memory could not be allocated
  10     `Internal`           Engine defect, including a caught panic
  11     `InvalidGraph`       See `TENSOR_IR_SPEC.md`
  12     `InputMismatch`      See `TENSOR_IR_SPEC.md`
  13     `IndexOutOfRange`    See `TENSOR_IR_SPEC.md`

**[P]** `matmul` checks for codes 1 to 8 in numeric order and reports the
first failure. All of these checks finish before any output is written.

------------------------------------------------------------------------

## 6. Batch execution API

**[D]** Semantics are per row; input is per batch.

``` rust
pub struct TensorBatch<'a> {
    pub descriptor: TensorDescriptor, // shape of one row
    pub data: BufferView<'a>,
    pub rows: usize,
    pub is_constant: bool,
}

pub struct TensorBatchOutput<'a> {
    pub descriptor: TensorDescriptor, // shape of one row
    pub data: MutableBufferView<'a>,
    pub rows: usize,
}

pub fn matmul(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError>;
```

-   **[D]** All rows of a batch share one dtype and shape.
-   **[D]** `rows` is the logical row count.
-   **[D]** `is_constant` means that the value is common to all rows. The
    buffer is not replicated.
-   **[P]** `rows` must be equal in both inputs and the output, including
    for constant inputs.
-   **[P]** The buffer holds exactly one tensor if `is_constant` is true,
    and exactly `rows` tensors otherwise. The output always holds
    `rows` tensors.
-   **[P]** `rows == 0` succeeds and writes nothing, after validation.
-   **[R]** With a rank-1 left input and a constant right input, a kernel
    may run the batch as one `[rows, n]` × `[n, m]` multiplication.

### 6.1 Variable-shape columns

**[D]** The engine groups rows by shape, above the `matmul` kernel, and
restores the original row order in the result. Fixed-shape columns are
implemented first; grouping follows.

------------------------------------------------------------------------

## 7. Memory contract

  Topic            Rule
  ---------------- ---------------------------------------------------
  Ownership        **[D]** Views never transfer ownership.
  Allocation       **[D]** The caller allocates the output buffer.
  Lifetime         **[P]** Buffers stay valid and unmoved until the
                   call returns. The engine keeps no pointer after it.
  Location         **[P]** Host memory only in Stage 1.
  Layout           **[P]** Dense, row-major, native-endian, with no
                   padding within or between rows.
  Length           **[P]** Exactly the size required by section 6.
  Alignment        **[P]** At least the element size (4 or 8 bytes).
                   Kernels must not assume more.
  Inputs           **[P]** Fully initialized, and not modified by
                   anyone during the call.
  Output, before   **[P]** May be uninitialized. The engine must not
                   read it before writing it.
  Output, success  **[P]** Every byte has been written.
  Output, error    **[D]** Unwritten if a check fails (codes 1 to 8),
                   otherwise unspecified. The caller must discard it.
  Aliasing         **[P]** The output must not overlap an input. The
                   two inputs may overlap.

**[P]** `MutableBufferView` must not expose `&mut [u8]` or `&mut [f32]`
over memory that may be uninitialized. It holds a raw pointer or
`&mut [MaybeUninit<u8>]`.

**[P]** Views are built safely from Rust slices. Building one from a raw
pointer is `unsafe`, and the caller guarantees the rules above. The
engine can check length, alignment, and null pointers only.

**[D]** Strides, other layouts, and device memory belong to a later
physical buffer descriptor. They are not part of the Stage 1 API.

------------------------------------------------------------------------

## 8. Execution contract

-   **[P]** `matmul` is synchronous and reentrant. It may be called from
    several threads at once with different outputs.
-   **[P]** A call uses only the calling thread. The host database owns
    parallelism, by running batches on its own threads.
-   **[P]** A call cannot be cancelled. The host checks for cancellation
    between batches and limits batch size accordingly.
-   **[R]** The numerical kernel and any scratch memory are internal.

------------------------------------------------------------------------

## 9. C ABI

**[D]** The C ABI is the execution API of the Tensor Engine. It has
functions for `matmul` (9.1) and for whole models (9.2). It has no
functions to build or inspect graphs: a host passes a graph as text, which
it need not understand.

### 9.1 `matmul`

**[D]** It keeps the boundary between resolving and executing. The caller
resolves the output type and size, allocates the output, and then
executes. Fixed-shape inputs need one resolve for type checking, and
variable-shape inputs one per group of equal shapes.

**[P]** The C ABI mirrors section 6. The `tensor-engine` crate implements it
as the static library `libtensor_engine.a`, with the header
`tensor-engine/include/tensor_engine.h`.

``` c
typedef struct {
    uint32_t dtype;
    uint32_t rank;
    const uint64_t *shape;
} te_descriptor;

typedef struct {
    te_descriptor descriptor;
    const void *data;
    uint64_t byte_len;
    uint64_t rows;
    uint8_t is_constant;      /* 0 or 1 */
} te_batch;

typedef struct {
    te_descriptor descriptor;
    void *data;
    uint64_t byte_len;
    uint64_t rows;
} te_batch_output;

typedef struct {
    uint32_t dtype;
    uint32_t rank;
    uint64_t shape[2];        /* first `rank` entries are used */
    uint64_t byte_len;        /* for all rows */
} te_matmul_result;

typedef struct {
    char message[256];        /* NUL-terminated UTF-8 */
} te_error;

uint32_t te_abi_version(void);

/* Both return a code from section 5.1. `error` may be NULL. */
int32_t te_matmul_resolve(const te_descriptor *lhs,
                          const te_descriptor *rhs,
                          uint64_t rows,
                          te_matmul_result *result,
                          te_error *error);

int32_t te_matmul(const te_batch *lhs,
                  const te_batch *rhs,
                  const te_batch_output *output,
                  te_error *error);
```

-   The caller compares `te_abi_version()` with the version it was built
    against before any other call.
-   `data` may be NULL only if `byte_len` is 0. `shape` may be NULL only
    if `rank` is 0.
-   A null `lhs`, `rhs`, `output`, `result`, or required `shape` gives
    `InvalidBuffer`. This and an unknown dtype are found while arguments
    are read, before the checks of `matmul`.
-   `te_matmul_resolve` needs no data. It fails with the codes of
    `matmul` for dtype, rank, shape, and size, and leaves `result`
    unwritten on failure. With `rows` 0 it only checks types, for use
    during planning.
-   **[D]** `te_matmul_result.byte_len` is the exact size of the whole
    output buffer: `rows` times the size of one result tensor. It is 0 if
    `rows` is 0. It does not depend on `is_constant`: if both inputs are
    constant, the output still holds `rows` tensors.
-   `is_constant` is true if it is not 0.
-   If `error` is not NULL, its message is always set. It is empty on
    success and may be truncated.
-   Panics must not cross the boundary. They are caught and returned as
    `Internal`.

### 9.2 Models

``` c
typedef struct {
    te_descriptor descriptor;
    const void *data;
    uint64_t byte_len;
} te_weight;

typedef struct {
    uint32_t dtype;
    uint32_t rank;
    uint64_t shape[TE_MAX_RANK];  /* 8 */
    uint64_t byte_len;            /* for all rows */
} te_model_result;

int32_t te_model_load(const char *graph, uint64_t graph_len,
                      const te_weight *weights, uint64_t weight_count,
                      te_model **model, te_error *error);
uint64_t te_model_input_count(const te_model *model);
uint64_t te_model_output_count(const te_model *model);
uint32_t te_model_input_dtype(const te_model *model, uint64_t index);
uint32_t te_model_output_dtype(const te_model *model, uint64_t index);
int32_t te_model_resolve(const te_model *model,
                         const te_descriptor *inputs, uint64_t input_count,
                         uint64_t rows,
                         te_model_result *results, uint64_t result_count,
                         te_error *error);
int32_t te_model_execute(const te_model *model,
                         const te_batch *inputs, uint64_t input_count,
                         const te_batch_output *outputs,
                         uint64_t output_count, te_error *error);
void te_model_release(te_model *model);
```

-   **[D]** A model is a graph (`TENSOR_IR_SPEC.md`, section 7) with its
    weights. Weights are bound to the shared inputs of the graph and
    `inputs` to the other ones, each in the order of the graph.
-   **[D]** The engine does not copy the weights. The host owns them and
    keeps them valid and unmodified until `te_model_release`. It can thus
    account for them and evict them.
-   **[D]** A model is immutable and has no session state. State such as a
    key-value cache is an input and an output. Several threads may use one
    model at once.
-   `te_model_load` checks the graph and the types and sizes of the weights.
-   Element types are known from the graph alone. Shapes need
    `te_model_resolve`. A planner can thus determine column types first.
-   Execution follows `TENSOR_IR_SPEC.md`, section 6. The other rules of 9.1
    for pointers, `byte_len`, `rows`, and errors apply here too.

------------------------------------------------------------------------

## 10. Open questions

None of these blocks Stage 1.

1.  Are rank-0 tensors distinct from SQL scalar values?
2.  What are the overflow and accumulation rules for integer dtypes?
3.  How is a wider accumulation dtype requested?
4.  What are the element-wise, `transpose`, `reshape`, and `reduce_sum`
    semantics?
5.  How does the ClickHouse Tensor type support NULL values?
6.  What is the grouping API for variable-shape columns?
7.  Tensor Object catalog, DDL, and transaction interaction.

------------------------------------------------------------------------

## 11. Stage 1 acceptance

Stage 1 is complete when tests show, for `Float32` and `Float64`:

1.  Vector × matrix and matrix × matrix, with one row and many rows.
2.  Constant and non-constant inputs on either side.
3.  Batched results within the section 3.2 bound of the exact result.
4.  NaN and infinity propagation.
5.  Zero dimensions and zero rows.
6.  Every error code from 2 to 8, with the output left unwritten. Code 1
    can arise only through the C ABI and is tested there.
7.  An uninitialized output buffer, with no undefined behavior reported
    by Miri.

NULL propagation is tested in the adapter in Stage 2.
