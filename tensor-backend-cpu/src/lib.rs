//! Single-threaded CPU backend for dense host tensors.

pub mod ops;

use std::mem::MaybeUninit;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

use tensor_core::{
    DType, Element, ErrorCode, MatmulDims, TensorBatch, TensorBatchOutput, TensorError,
    validate_matmul,
};

/// Multiplies each row of `lhs` by the matching row of `rhs`.
///
/// Semantics, checks, and the memory contract are defined in
/// `docs/tensor_core_semantics_specification_v0.1.md`. On success every output
/// element is initialized. On error the output must be discarded.
pub fn matmul(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    let dims = validate_matmul(lhs, rhs, output)?;
    match output.descriptor.dtype {
        DType::Float32 => run::<f32>(lhs, rhs, output, dims),
        DType::Float64 => run::<f64>(lhs, rhs, output, dims),
        other => Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            format!("matmul does not support {other:?}"),
        )),
    }
}

trait Float:
    Element
    + Default
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
{
    fn from_f64(value: f64) -> Self;
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
    fn recip(self) -> Self;
    fn is_nan(self) -> bool;
}

macro_rules! impl_float {
    ($($ty:ty),*) => {$(
        impl Float for $ty {
            fn from_f64(value: f64) -> Self {
                value as $ty
            }
            fn exp(self) -> Self {
                self.exp()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn recip(self) -> Self {
                self.recip()
            }
            fn is_nan(self) -> bool {
                self.is_nan()
            }
        }
    )*};
}
impl_float!(f32, f64);

fn run<T: Float>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    dims: MatmulDims,
) -> Result<(), TensorError> {
    let rows = output.rows;
    let a = lhs.data.as_slice::<T>()?;
    let b = rhs.data.as_slice::<T>()?;
    // SAFETY: only initialized values are written below.
    let out = unsafe { output.data.as_uninit_slice::<T>()? };
    if out.is_empty() {
        return Ok(());
    }

    // Lengths of one row. These cannot overflow: the output is not empty, so
    // `k`, `m`, and `rows` are not 0, and validation checked the products.
    let MatmulDims { k, n, m } = dims;
    let (a_len, b_len, out_len) = (k * n, n * m, k * m);

    match (lhs.is_constant, rhs.is_constant) {
        // Stacking the left rows gives one [rows * k, n] × [n, m] product.
        (false, true) => kernel(a, b, out, n, m),
        (true, true) => {
            kernel(a, b, &mut out[..out_len], n, m);
            for row in 1..rows {
                out.copy_within(..out_len, row * out_len);
            }
        }
        (lhs_constant, false) => {
            for row in 0..rows {
                let a_start = if lhs_constant { 0 } else { row * a_len };
                kernel(
                    &a[a_start..a_start + a_len],
                    &b[row * b_len..(row + 1) * b_len],
                    &mut out[row * out_len..(row + 1) * out_len],
                    n,
                    m,
                );
            }
        }
    }
    Ok(())
}

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
///
/// Scans `b` in memory order, so the inner loop vectorizes.
fn kernel<T: Float>(a: &[T], b: &[T], out: &mut [MaybeUninit<T>], n: usize, m: usize) {
    for (i, out_row) in out.chunks_exact_mut(m).enumerate() {
        // Writing zeros first also gives the defined result for `n == 0`.
        out_row.fill(MaybeUninit::new(T::default()));
        // SAFETY: every element of `out_row` was initialized just above, and
        // `MaybeUninit<T>` has the same layout as `T`.
        let out_row = unsafe { &mut *(out_row as *mut [MaybeUninit<T>] as *mut [T]) };

        for (p, &x) in a[i * n..(i + 1) * n].iter().enumerate() {
            // No shortcut for x == 0: it would hide NaN and infinity in `b`.
            for (y, &z) in out_row.iter_mut().zip(&b[p * m..(p + 1) * m]) {
                *y += x * z;
            }
        }
    }
}
