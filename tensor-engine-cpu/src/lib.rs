//! Single-threaded CPU backend for dense host tensors.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod bytes;
mod int8;
pub mod ops;
mod q8;

use std::mem::MaybeUninit;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

use tensor_engine_core::{
    DType, Element, ErrorCode, MatmulDims, Q8Block, TensorBatch, TensorBatchOutput, TensorError,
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
    match (lhs.descriptor.dtype, rhs.descriptor.dtype) {
        (DType::Float32, DType::Float32) => run::<f32, f32>(lhs, rhs, output, dims),
        (DType::Float32, DType::Int8) => run::<f32, i8>(lhs, rhs, output, dims),
        (DType::Float32, DType::Q8_0) => run::<f32, Q8Block>(lhs, rhs, output, dims),
        (DType::Float64, DType::Float64) => run::<f64, f64>(lhs, rhs, output, dims),
        (lhs, rhs) => Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            format!("matmul does not support {lhs:?} and {rhs:?}"),
        )),
    }
}

/// What the right operand of a product of `T` is stored as. Its type decides
/// how the product is computed.
trait Matrix<T>: Element {
    /// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
    fn multiply(
        a: &[T],
        b: &[Self],
        out: &mut [MaybeUninit<T>],
        n: usize,
        m: usize,
    ) -> Result<(), TensorError>;
}

impl<T: Float> Matrix<T> for T {
    fn multiply(
        a: &[T],
        b: &[T],
        out: &mut [MaybeUninit<T>],
        n: usize,
        m: usize,
    ) -> Result<(), TensorError> {
        kernel(a, b, out, n, m);
        Ok(())
    }
}

impl Matrix<f32> for i8 {
    fn multiply(
        a: &[f32],
        b: &[i8],
        out: &mut [MaybeUninit<f32>],
        n: usize,
        m: usize,
    ) -> Result<(), TensorError> {
        int8::multiply(a, b, out, n, m)
    }
}

impl Matrix<f32> for Q8Block {
    fn multiply(
        a: &[f32],
        b: &[Q8Block],
        out: &mut [MaybeUninit<f32>],
        n: usize,
        m: usize,
    ) -> Result<(), TensorError> {
        q8::multiply(a, b, out, n, m)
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
    /// Does the work of `kernel` with vector instructions, if the CPU has them.
    fn vector_kernel(
        a: &[Self],
        b: &[Self],
        out: &mut [MaybeUninit<Self>],
        n: usize,
        m: usize,
    ) -> bool;
}

macro_rules! impl_float {
    ($($ty:ty => $module:ident),*) => {$(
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
            #[cfg(target_arch = "x86_64")]
            fn vector_kernel(
                a: &[Self],
                b: &[Self],
                out: &mut [MaybeUninit<Self>],
                n: usize,
                m: usize,
            ) -> bool {
                if !avx2::is_available() {
                    return false;
                }
                // SAFETY: the CPU has the instructions.
                unsafe { avx2::$module::multiply(a, b, out, n, m) };
                true
            }
            #[cfg(not(target_arch = "x86_64"))]
            fn vector_kernel(
                _: &[Self],
                _: &[Self],
                _: &mut [MaybeUninit<Self>],
                _: usize,
                _: usize,
            ) -> bool {
                false
            }
        }
    )*};
}
impl_float!(f32 => float32, f64 => float64);

fn run<T: Float, M: Matrix<T>>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    dims: MatmulDims,
) -> Result<(), TensorError> {
    let rows = output.rows;
    let a = lhs.data.as_slice::<T>()?;
    let b = rhs.data.as_slice::<M>()?;
    // SAFETY: only initialized values are written below.
    let out = unsafe { output.data.as_uninit_slice::<T>()? };
    if out.is_empty() {
        return Ok(());
    }

    // Lengths of one row. These cannot overflow: the output is not empty, so
    // `k`, `m`, and `rows` are not 0, and validation checked the products.
    let MatmulDims { k, n, m } = dims;
    let (a_len, b_len, out_len) = (k * n, n / M::LEN * m, k * m);

    match (lhs.is_constant, rhs.is_constant) {
        // Stacking the left rows gives one [rows * k, n] × [n, m] product.
        (false, true) => M::multiply(a, b, out, n, m)?,
        (true, true) => {
            M::multiply(a, b, &mut out[..out_len], n, m)?;
            for row in 1..rows {
                out.copy_within(..out_len, row * out_len);
            }
        }
        (lhs_constant, false) => {
            for row in 0..rows {
                let a_start = if lhs_constant { 0 } else { row * a_len };
                M::multiply(
                    &a[a_start..a_start + a_len],
                    &b[row * b_len..(row + 1) * b_len],
                    &mut out[row * out_len..(row + 1) * out_len],
                    n,
                    m,
                )?;
            }
        }
    }
    Ok(())
}

/// Dense `[_, n] × [n, m]`. Initializes all of `out`. `m` must not be 0.
fn kernel<T: Float>(a: &[T], b: &[T], out: &mut [MaybeUninit<T>], n: usize, m: usize) {
    if !T::vector_kernel(a, b, out, n, m) {
        portable_kernel(a, b, out, n, m);
    }
}

/// `kernel` for any CPU.
///
/// Scans `b` in memory order, so the inner loop vectorizes.
fn portable_kernel<T: Float>(a: &[T], b: &[T], out: &mut [MaybeUninit<T>], n: usize, m: usize) {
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

#[cfg(test)]
mod tests {
    use super::*;

    type Kernel<T> = fn(&[T], &[T], &mut [MaybeUninit<T>], usize, usize);

    fn multiply<T: Float>(kernel: Kernel<T>, a: &[T], b: &[T], n: usize, m: usize) -> Vec<T> {
        let rows = a.len() / n;
        let mut out = Box::new_uninit_slice(rows * m);
        kernel(a, b, &mut out, n, m);
        // SAFETY: kernels initialize all of `out`. Miri checks this claim.
        unsafe { out.assume_init() }.into_vec()
    }

    /// Row counts and widths around the sizes of tiles, panels, and vectors,
    /// and an `n` for which `b` is copied in several parts.
    fn sizes() -> Vec<[usize; 3]> {
        if cfg!(miri) {
            return vec![[1, 9, 11], [13, 3, 17], [12, 2, 16], [2, 8, 3]];
        }
        let mut sizes = vec![[13, 5000, 100]];
        for rows in [1, 2, 11, 12, 13, 14, 15, 16, 17, 18] {
            for n in [1, 7, 8, 9, 16, 33] {
                for m in [1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33] {
                    sizes.push([rows, n, m]);
                }
            }
        }
        sizes
    }

    /// Small integers, whose products and sums are exact.
    fn ints<T: Float>(len: usize, step: usize) -> Vec<T> {
        (0..len)
            .map(|i| T::from_f64((i * step % 23) as f64 - 11.0))
            .collect()
    }

    fn kernels_are_exact<T: Float + std::fmt::Debug>() {
        for [rows, n, m] in sizes() {
            let (a, b) = (ints::<T>(rows * n, 7), ints::<T>(n * m, 5));
            let mut expected = vec![T::default(); rows * m];
            for (i, sum) in expected.iter_mut().enumerate() {
                for p in 0..n {
                    *sum += a[i / m * n + p] * b[p * m + i % m];
                }
            }
            for used in [kernel::<T> as Kernel<T>, portable_kernel::<T>] {
                assert_eq!(multiply(used, &a, &b, n, m), expected, "{rows} {n} {m}");
            }
        }
    }

    #[test]
    fn vector_and_portable_kernels_are_exact_for_integers() {
        kernels_are_exact::<f32>();
        kernels_are_exact::<f64>();
    }

    /// The database chooses how many rows it passes at once. That must not
    /// change a result, even by rounding.
    #[test]
    fn results_do_not_depend_on_the_number_of_rows() {
        for [rows, n, m] in sizes() {
            let value = |i: usize| (i as f32 * 0.7).sin();
            let a: Vec<f32> = (0..rows * n).map(value).collect();
            let b: Vec<f32> = (0..n * m).map(value).collect();
            let single: Vec<f32> = (a.chunks_exact(n))
                .flat_map(|a| multiply(kernel, a, &b, n, m))
                .collect();
            assert_eq!(multiply(kernel, &a, &b, n, m), single, "{rows} {n} {m}");
        }
    }
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
