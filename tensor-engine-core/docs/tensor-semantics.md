# Tensor semantics

Use a `TensorDescriptor` to specify the element type and shape of one row. A `TensorBatch` adds the logical
row count, a borrowed buffer, and a flag indicating whether all rows use
one stored value. Keeping the row count separate lets a planner infer a type
before it knows how many rows a query will return.

## Shapes and storage

Shapes list dimensions from outermost to innermost. An empty list `[]`
describes one scalar. A zero dimension describes an empty tensor. Dense
elements are contiguous in row-major order, except for `Q8_0` matrices.
There are no strides, padding between rows, or per-element null flags.
A host that supports nullable columns must decide how to handle missing rows.

| Dtype | Rust storage | Alignment in bytes | Meaning |
| --- | --- | ---: | --- |
| `Float32` | `f32` | 4 | Floating-point values |
| `Float64` | `f64` | 8 | Floating-point values |
| `UInt32` | `u32` | 4 | Zero-based indices |
| `Int8` | `i8` | 1 | Signed integers with no embedded scale |
| `UInt8` | `u8` | 1 | Unsigned integers, such as the channels of an image |
| `Q8_0` | `Q8Block` | 1 | 32 weights in 34 bytes |

Each Q8_0 matrix has shape `[n, m]` with `n` a multiple of 32. Store the
blocks of column 0 first, then column 1, and so on. Each block contains
two little-endian bytes encoding an IEEE binary16 scale followed by 32 signed
bytes. Multiply each signed value by the block scale to recover its weight.
For higher ranks, the leading axes enumerate these matrices in row-major order.

## Plan a direct product

`infer_matmul` accepts `[n] × [n, m] → [m]` and
`[k, n] × [n, m] → [k, m]`. Leading batch axes within a tensor are available
through the graph API. The direct API batches with `TensorBatch::rows`.

| Left | Right | Output |
| --- | --- | --- |
| `Float32` | `Float32`, `Int8` or `Q8_0` | `Float32` |
| `Float64` | `Float64` | `Float64` |

Products with 8-bit weights round the left operand in blocks. In a graph,
`(matmul x (dequantize w))` does not round it. For plain
`Int8` weights the caller supplies any weight scales separately. Multiplying
by a matrix with a zero inner dimension gives a zero-filled result.

```rust
use tensor_engine_core::{infer_matmul, DType, TensorDescriptor, TensorError};

fn main() -> Result<(), TensorError> {
    let features = TensorDescriptor::new(DType::Float32, [64]);
    let weights = TensorDescriptor::new(DType::Q8_0, [64, 3]);
    let result = infer_matmul(&features, &weights)?;
    assert_eq!(weights.byte_size(1)?, 3 * 2 * 34);
    assert_eq!(result.shape, [3]);
    assert_eq!(result.byte_size(10)?, 10 * 3 * 4);
    Ok(())
}
```

## Bind buffers

Use `descriptor.byte_size(count)` for allocation and `dtype.align()` for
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
| 1 | `UnsupportedDType` | Is the type supported by this operation? |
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
