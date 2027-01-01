# CPU execution

Call `matmul` for a checked direct product. It consumes two borrowed inputs
and initializes the caller's output. The call is synchronous and uses one
thread. Hosts can schedule independent batches on separate threads.

For matching plain integer types, `matmul_integer_tiled` takes the same
three arguments as `matmul` followed by a nonzero K depth
(`std::num::NonZeroUsize`). It scans consecutive weight rows in panels,
keeping 32 output columns at a time. Each dot product has a 192-bit
accumulator. Saturation occurs after the final panel. The ordinary
`matmul` entry point remains available as an independent reference.

## One matrix, many rows

For a constant right operand, adjacent input vectors can use one larger
matrix multiplication. Mark a shared matrix with `is_constant: true` and
give it the full logical row count. If both operands are constant the kernel
computes the first result and copies it to the remaining rows.

```rust
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError, infer_matmul,
};
use tensor_engine_cpu::matmul;

fn main() -> Result<(), TensorError> {
    let x = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        rows: 2, is_constant: false,
        data: BufferView::from_slice(&[127.0f32, 1.0, 0.0, -127.0]),
    };
    let w = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int8, [2, 1]),
        rows: 2, is_constant: true,
        data: BufferView::from_slice(&[2i8, 3]),
    };
    let mut y = [0.0f32; 2];
    matmul(&x, &w, &mut TensorBatchOutput {
        descriptor: infer_matmul(&x.descriptor, &w.descriptor)?,
        rows: 2, data: MutableBufferView::from_slice(&mut y),
    })?;
    assert_eq!(y, [257.0, -381.0]);
    Ok(())
}
```

## Keep a packed matrix

With 12 left rows or more, a plain floating-point product can copy the right matrix into
panels. To multiply many batches by one matrix, copy it once with
`PackedMatrix::new` and pass the copy to `matmul_packed`. The result is the
same to the last bit. The copy takes about as much memory as the matrix.

## Half storage

To store a matrix in two bytes per element, use
`TensorDescriptor::encoded(DType::Float32, Encoding::Float16, shape)`
with a slice of `Float16`, or use `Encoding::BFloat16` and `BFloat16`.
Convert values with `Float16::from(x)` or `BFloat16::from(x)` for an
`f32` input. Both formats use row-major order.

Either side of a Float32 product can use either storage format. The
portable CPU kernel widens values on load, multiplies and accumulates in
Float32, and writes plain Float32 results. It needs no full-size decoded
copy. For a half-encoded left operand, `matmul_packed` reads the original
matrix instead of the packed panels. Use `ops::dequantize` to expand a
tensor before passing it to an operator that needs plain Float32 values.

## Quantization scales

For `Float32 × Int8` and `Float32 × Q8_0` the public result is `Float32`.
Inside the kernel, both factors in each product are 8-bit integers.

1. Split each input row into groups of up to 32 values. A group has scale
   `s = max(abs(x)) / 127`. An all-zero group contributes zero for finite
   weights. A group containing NaN or infinity makes the row's products NaN.
2. Round `x / s` to the nearest integer, with ties to even under the default
   floating-point environment. The fast path multiplies by the reciprocal.
   For tiny nonzero inputs the fallback divides by a representable scale.
3. Sum the integer products of each group in a 32-bit integer. Convert that
   sum to `Float32`, apply the scale factors and accumulate across groups.

For **Q8_0**, multiply each group sum by both the input scale and the
column block's embedded weight scale. Each column consists of complete
32-element blocks. For **Int8**, only the input scale is part of the
kernel. If weights have one scale per column, multiply the finished output
by that vector once. This works because each term in a column shares the
same weight scale. The example above uses a weight scale of one.

## Dispatch and accuracy

The kernels are chosen at run time, the best ones that the CPU has. On x86-64
the floating-point kernels use AVX-512, or AVX2 with FMA. The 8-bit kernels
use AVX-512 VNNI, AVX-VNNI, or AVX2 with FMA and F16C. On ARM64 they use NEON,
and the 8-bit kernels need its dot product instructions. Other CPUs use
portable Rust. The implementation chooses between direct reads and packing
panels according to the shape. Benchmark both single-row and batched calls
with representative weights.

Floating-point products may differ in the last bits when summation order
or fused operations change. For a plain floating-point dot product of
length `n`, the test suite uses the bound
`|computed − exact| ≤ (n u / (1 − n u)) Σ |aᵢ bᵢ|`, where `u` is the unit
roundoff, `n u < 1` and no intermediate overflows or underflows. Quantization
introduces a separate error. Compare 8-bit kernels against rounded inputs.

## Low-level operators

Functions in `ops` expect compatible shapes and dtypes. Invalid combinations
can panic. For user-supplied expressions, validate and resolve a graph
through `tensor-engine-ir` and run it with `tensor-engine-runtime`.
Discard every output on failure.
