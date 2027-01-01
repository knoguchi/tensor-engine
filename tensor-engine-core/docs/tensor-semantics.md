# Tensor semantics

Use a `TensorDescriptor` to specify the element type, the encoding and the shape
of one row. A `TensorBatch` adds the logical row count, a borrowed buffer, and a flag indicating whether all rows use
one stored value. Keeping the row count separate lets a planner infer a type
before it knows how many rows a query will return.

## Shapes and storage

Shapes list dimensions from outermost to innermost. An empty list `[]`
describes one scalar. A zero dimension describes an empty tensor. There are
no strides, padding between rows, or per-element null flags.
A host that supports nullable columns must decide how to handle missing rows.

Three separate things describe the bytes of a value:

| Question | Answer | Where |
| --- | --- | --- |
| What is an element? | `DType`, such as `Float32` | in the descriptor |
| How are the elements of a tensor stored? | `Encoding`, such as `Plain` | in the descriptor |
| How is a block of a column compressed? | a column codec, such as `ALP` | in the first byte of the block |

## Element types

| Dtype | Rust storage | Bytes and alignment | Meaning |
| --- | --- | ---: | --- |
| `Float32`, `Float64` | `f32`, `f64` | 4, 8 | Floating-point values |
| `Int8`, `Int16`, `Int32`, `Int64` | `i8` to `i64` | 1, 2, 4, 8 | Signed integers with no embedded scale |
| `UInt8`, `UInt16`, `UInt32`, `UInt64` | `u8` to `u64` | 1, 2, 4, 8 | Unsigned integers. `UInt32` also for zero-based indices |

### Arithmetic precision

For plain matching types, `add`, `mul`, `reduce_sum` and `matmul` preserve the
input type at every operator boundary. The graph needs no casts or widened
copies of input tensors.

* Integer addition and multiplication use at least twice the input width.
  For example, `UInt8` multiplication computes 200 × 2 as 400 internally
  and stores 255. Signed results clamp at either end of the output range.
* Integer sums and dot products clamp the final result of each output
  element. Opposite terms can cancel even after the partial sum exceeds
  the output range. For example, the Int8 dot product of [100, 100] and
  [2, −2] gives 0. A separate `mul` followed by `reduce_sum` gives −1,
  because the intermediate tensor holds [127, −128].
* For Float32 `reduce_sum`, the CPU and CUDA accumulate in Float64.
  Metal uses compensated Float32 addition with power-of-two scaling.
  Float32 products, elementwise operations and Float64 arithmetic retain
  their existing precision. Floating overflow can yield infinity.
  Reduction order and rounding can differ between devices.

These rules describe individual graph operators. Specialized quantized
products and their grouped reductions retain their own precision policies.

## Encodings

An encoding has a size that depends only on the shape. So an encoded tensor
can be an operand, and an operator that supports the encoding reads it as it is.

| Encoding | Element types | Values | Size | Read as it is by |
| --- | --- | --- | --- | --- |
| `Plain` | all | exact | the bytes of the type for each element | every operator that accepts the type |
| `Float16` | `Float32` | IEEE binary16 | 2 bytes per element | either side of `matmul`, `dequantize` |
| `BFloat16` | `Float32` | bfloat16 | 2 bytes per element | either side of `matmul`, `dequantize` |
| `Q8_0` | `Float32` | rounded to 8 bits | 34 bytes for 32 elements | `matmul` on the right, `gather`, `dequantize` |

Plain and 16-bit floating storage use contiguous row-major order.
The two-byte formats use native byte order and two-byte alignment.
Use `Float16::from(x)` or `BFloat16::from(x)` to pack an `f32` before
upload. The tuple field holds the raw `u16`. Use `f32::from(value)` to
expand a stored value.

Both conversions round to nearest with ties to even. Finite overflow
rounds to signed infinity. Underflow can produce a subnormal or signed
zero. Packing preserves the NaN sign and high payload bits and sets the
quiet bit. Expanding a raw word preserves all stored bits, including
signaling NaNs. Subsequent arithmetic may quiet NaNs or flush subnormals.

Float16 has ten fraction bits and a largest finite value of 65504.
BFloat16 has seven fraction bits and the exponent width of Float32.
The standard `matmul` path uses Float32 products, accumulation and output
for both formats. Rounding the inputs
can still affect a dot product severely when terms nearly cancel.
Use `dequantize` before operations that require plain storage. The
runtime does not implicitly round their results back to 16 bits.

The elements of a `Q8_0` tensor are `Float32` numbers, and `Q8Block` is how
they are stored. Each matrix has shape `[n, m]` with `n` a multiple of 32. Store
the blocks of column 0 first, then column 1, and so on. Each block contains
two little-endian bytes encoding an IEEE binary16 scale followed by 32 signed
bytes. Multiply each signed value by the block scale to recover its weight.
For higher ranks, the leading axes enumerate these matrices in row-major order.
GGUF files use the same blocks and the same name.

`descriptor.dtype` does not tell how the bytes are stored. Code that reads
elements from a buffer has to check `descriptor.plain()`, which is the element
type of `Plain` tensors and `None` for encoded ones.

### Direct 16-bit arithmetic

Use `native_half::HalfOp` when the result must retain the input format.
Both operands must use the same format and contain at least one element.
`Add`, `Sub` and `Mul` apply elementwise to equal-length slices.
`MatMul` multiplies row-major matrices and rounds **each product** to
the input format before adding it to the running sum.

* `Accumulation::Native` rounds the sum to the operand format after each addition.
* `Accumulation::Float32` keeps the sum in Float32 and rounds it on output.
  Wider accumulation cannot recover precision lost in the products.

For example, the Float16 dot product of [2048, 1, −2048] with [1, 1, 1]
gives 0 with native accumulation because 2049 rounds to 2048. Float32
accumulation gives 1. Both modes add terms in increasing inner index order.

```rust
use tensor_engine_core::{Encoding, native_half::{Accumulation, HalfOp}};

let op = HalfOp::MatMul { m: 1, k: 3, n: 1, accumulation: Accumulation::Float32 };
// Input sizes count bytes. The returned length counts output elements.
assert_eq!(op.output_len(Encoding::Float16, 6, 6).unwrap(), 1);
```

Use `tensor_engine_cpu::native_half::compute(op, &left, &right)` as a
software reference with slices of `Float16` or `BFloat16`.

On CUDA and Metal, upload both slices as contiguous graph buffers on
the same device and call `device.native_half(op, encoding, &lhs, &rhs)`.
Specify the actual encoding of both buffers. The returned buffer stays
resident. Unsupported formats return an error without CPU fallback.
The existing graph MatMul still widens both inputs before multiplication.

CUDA requires SM75 for Float16 and SM80 for BFloat16. Metal requires
Metal 3.1 and device support for BFloat16. Halfway values round to the
nearest even significand. Overflow can produce infinity in the product or at
the final store even with a Float32 sum. On M4 Pro Metal, BFloat16
subnormal inputs and results can become zero. Use Float32 if values
in that range must survive.

## Column codecs

The blocks of a ClickHouse column can be compressed with codecs. These are not
encodings of a tensor: the size of a block depends on its values, and a block
does not have to start at a row. So a block is decoded to a `Plain` tensor
before an operator reads it.

| Codec | Element types | Values | How |
| --- | --- | --- | --- |
| `ALP` | floats | exact | decimals as small integers with a common exponent, or a dictionary of the high bits |
| `T64` | integers | exact | only the bits in which the values of the block differ |

ClickHouse chooses these two for floats and integers with
`enable_adaptive_codec_selection`. The CPU, CUDA and Metal backends decode all their
variants. CUDA decodes them in device memory, so only the compressed bytes are
sent there. See [decode columns](../../tensor-engine/docs/c-api.md#decode-columns).

A `T64` block has a type number, which tells the width of the values and how to
restore the sign. That is not a `DType`: `Enum8`, for example, is stored without
a sign but its values are `Int8`. So the caller tells the `DType` from the schema
of the table, and decoding fails if its width differs from that of the block.
`codec::T64_LAYOUTS` in this crate is the only list of the type numbers. The CPU
reads it, and the CUDA kernel gets it as an argument.

### Reduce a compressed block

The Rust column APIs return a `BlockSummary` per block. The minimum and
maximum retain the exact low bits of the declared type. The two counts
are the number of valid values and the number of nonzero values. NaNs are
ignored. Both zeros count as zero and negative zero sorts first. With no
valid values all fields are zero. An incomplete leading T64 value is skipped.

On CPU, `tensor_engine_cpu::codec::summarize` consumes one ALP vector or
T64 matrix at a time. On CUDA, pass zero as `EncodedBlock.output` to
`Decoder::summarize` and keep the original `output_bytes`. Allocate scratch
with `Decoder::summary_scratch_bytes` and check each failure flag after
stream completion. ALP applies exceptions in shared memory before reduction.
T64 feeds reconstructed integers directly to the reduction. A nonzero
output pointer also requests a decoded column for subsequent use.

On Metal, call `Device::decode(block, dtype, &mut output)` or
`Device::summarize(block, dtype, decoded_bytes)`. Both calls wait for the
GPU. The host validates the framing and exception positions. Metal unpacks
values and checks dictionary indices. Direct reduction allocates one
32-byte summary per group of up to 1,024 values and a final summary.
A T64 prefix gets its own group and contributes no values.

These are column operations outside the tensor graph.

## Plan a direct product

`infer_matmul` accepts `[n] × [n, m] → [m]` and
`[k, n] × [n, m] → [k, m]`. Leading batch axes within a tensor are available
through the graph API. The direct API batches with `TensorBatch::rows`.

| Left | Right | Output |
| --- | --- | --- |
| `Float32` with plain or 16-bit storage | `Float32` with plain or 16-bit storage | `Float32` |
| Plain `Float32` | `Float32`, also encoded as `Q8_0`, or `Int8` | `Float32` |
| `Float64` | `Float64` | `Float64` |
| Any integer | Same integer | Same integer |

Float32 products with 8-bit weights round the left operand in blocks. In a graph,
`(matmul x (dequantize w))` does not round it. For plain
`Int8` weights the caller supplies any weight scales separately. Multiplying
by a matrix with a zero inner dimension gives a zero-filled result.

```rust
use tensor_engine_core::{infer_matmul, DType, Encoding, TensorDescriptor, TensorError};

fn main() -> Result<(), TensorError> {
    let features = TensorDescriptor::new(DType::Float32, [64]);
    let weights = TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [64, 3]);
    let result = infer_matmul(&features, &weights)?;
    assert_eq!(weights.byte_size(1)?, 3 * 2 * 34);
    assert_eq!(result.shape, [3]);
    assert_eq!(result.byte_size(10)?, 10 * 3 * 4);
    Ok(())
}
```

### Sparse left operands

Use `Coo::new` for zero-based row and column coordinates, or `Csr::new`
for row offsets and column indices. Both use Float32 values and UInt32
indices. Dimensions must be positive. Empty rows and completely empty
sets of entries are valid.

```rust
use tensor_engine_core::{sparse::{Coo, Duplicates}, TensorError};

fn main() -> Result<(), TensorError> {
    let entries = Coo::new(3, 2, &[2, 0, 2], &[1, 0, 1], &[4., 2., -1.])?;
    let left = entries.to_csr(Duplicates::Sum)?;
    assert_eq!(left.offsets(), &[0, 1, 1, 2]);
    assert_eq!(left.indices(), &[0, 1]);
    assert_eq!(left.values(), &[2., 3.]);
    Ok(())
}
```

Convert once and reuse the CSR matrix. Each row stores columns in ascending
order. Repeated coordinates add in input order with `Duplicates::Sum`.
Choose `Duplicates::Reject` to report them as errors instead.

Call `tensor_engine_cpu::sparse::matmul(&left, &right, width)` with a
row-major Float32 slice of shape `[left.cols(), width]`. The result has
shape `[left.rows(), width]`. Omitted entries skip multiplication, while
stored zeros still multiply their corresponding values, including NaN and
infinity.

On CUDA and Metal, call `device.upload_csr(&left)` once and keep the
returned matrix on the same device as the dense Float32 buffer. Use
`device.sparse_matmul(&matrix, &right_buffer, width)` to produce a dense
device buffer. The output can be the right operand of another product.
This direct Rust API requires explicit selection of sparse storage.

## Bind buffers

Use `descriptor.byte_size(count)` for allocation and `descriptor.align()` for
alignment. The length must match exactly. For a constant input, `count` is
one even for a batch with zero logical rows. For every other input and for
all outputs it is the logical row count. All batches agree on that count.

Prefer `BufferView::from_slice` and `MutableBufferView::from_slice`. When
using raw pointers, keep each region within one allocation and at most
`isize::MAX` bytes long. Input bytes must remain initialized and immutable.
Inputs can overlap each other. Each output needs exclusive access and may
start uninitialized. Read an output only after the operation succeeds.

## Handling errors

Use `TensorError::code` for control flow and `message` for diagnostics. Error
codes have stable numeric values shared with the C header. A direct product
checks types, shapes, output descriptors, row counts and buffers before
writing. After any failed operation discard the output.

| Code | Name | Check |
| ---: | --- | --- |
| 1 | `UnsupportedDType` | Does this operation support the type and the encoding? |
| 2 | `DTypeMismatch` | Is this pair of types allowed? |
| 3 | `UnsupportedRank` | Check the number of axes. |
| 4 | `ShapeMismatch` | Check dimensions, axes and block boundaries. |
| 5 | `OutputMismatch` | Resolve the output count, types and shapes again. |
| 6 | `RowCountMismatch` | Give constant batches the full logical row count. |
| 7 | `SizeOverflow` | Check dimension products and batch length. |
| 8 | `InvalidBuffer` | Check byte length, alignment and null pointers. |
| 9 | `ResourceExhausted` | Scratch allocation failed. Try a smaller batch. |
| 10 | `Internal` | Report the failing operation and descriptors. |
| 11 | `InvalidGraph` | Check syntax, names and outputs. |
| 12 | `InputMismatch` | Check binding order, descriptors and shared inputs. |
| 13 | `IndexOutOfRange` | Check indices against the selected axis. |
| 14 | `Cancelled` | The caller ended a loop or a query. |
