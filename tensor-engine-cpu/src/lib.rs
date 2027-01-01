#![doc = include_str!("../docs/cpu-execution.md")]

#[cfg(all(test, target_arch = "aarch64"))]
mod arm64;
mod bytes;
pub mod codec;
mod exp;
mod half;
mod int8;
pub mod native_half;
pub mod ops;
mod packed;
mod q8;
pub mod sparse;
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(unused)
)]
mod vector;
mod widen;
pub use widen::matmul_integer_tiled;
#[doc(hidden)]
pub use widen::{capped_product, sum_partial};

use std::mem::MaybeUninit;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

pub use packed::{PackedMatrix, matmul_packed};
use tensor_engine_core::{
    DType, Element, Encoding, ErrorCode, MatmulDims, Q8Block, TensorBatch, TensorBatchOutput,
    TensorError, validate_matmul,
};
use vector::{Panels, Simd};

/// Multiplies each row of `lhs` by the matching row of `rhs`.
///
/// Uses [`validate_matmul`] before writing. On success every output element
/// is initialized. On error discard the output.
pub fn matmul(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    let dims = validate_matmul(lhs, rhs, output)?;
    if lhs.descriptor.encoding.is_half() || rhs.descriptor.encoding.is_half() {
        return half::product(lhs, rhs, None, output, Some(dims));
    }
    if rhs.descriptor.encoding == Encoding::Q8_0 {
        return run::<f32, Q8Block>(lhs, rhs, output, dims);
    }
    if !lhs.descriptor.dtype.is_float() {
        return widen::matmul(lhs, rhs, output, dims);
    }
    match (lhs.descriptor.dtype, rhs.descriptor.dtype) {
        (DType::Float32, DType::Float32) => run::<f32, f32>(lhs, rhs, output, dims),
        (DType::Float32, DType::Int8) => run::<f32, i8>(lhs, rhs, output, dims),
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
    fn sqrt(self) -> Self;
    fn recip(self) -> Self;
    fn abs(self) -> Self;
    /// If one is NaN, the other one.
    fn larger(self, other: Self) -> Self;
    fn smaller(self, other: Self) -> Self;
    fn is_nan(self) -> bool;
    /// An element and its position as one integer.
    type Key: Ord + Copy;
    /// Smaller for larger elements, then for lower positions. NaN comes last.
    fn key(self, position: u32) -> Self::Key;
    fn position(key: Self::Key) -> u32;
    /// Does the work of `kernel` with vector instructions, which must be
    /// available.
    fn vector_kernel(
        simd: Simd,
        a: &[Self],
        b: &[Self],
        panels: Option<&Panels>,
        out: &mut [MaybeUninit<Self>],
        n: usize,
        m: usize,
    );
    /// Copies the `[n, m]` matrix `b` for `vector_kernel` with the same
    /// instructions. Returns `None` without memory for the copy.
    fn pack(simd: Simd, b: &[Self], n: usize, m: usize) -> Option<(Box<Panels>, usize)>;
}

macro_rules! impl_float {
    ($($ty:ty => $module:ident, $bits:ty, $key:ty);*) => {$(
        impl Float for $ty {
            fn from_f64(value: f64) -> Self {
                value as $ty
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn recip(self) -> Self {
                self.recip()
            }
            fn abs(self) -> Self {
                self.abs()
            }
            fn larger(self, other: Self) -> Self {
                // Rust permits either zero on a tie. Equal non-NaNs differ
                // only in the zero sign. Keep it for max iff both are -0.
                if self == other {
                    Self::from_bits(self.to_bits() & other.to_bits())
                } else {
                    self.max(other)
                }
            }
            fn smaller(self, other: Self) -> Self {
                // For min, either negative zero wins.
                if self == other {
                    Self::from_bits(self.to_bits() | other.to_bits())
                } else {
                    self.min(other)
                }
            }
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            type Key = $key;
            fn key(self, position: u32) -> $key {
                const SIGN: $bits = 1 << (<$bits>::BITS - 1);
                // Adding 0 makes -0 equal to 0.
                let bits = (self + 0.0).to_bits();
                let descending = if self.is_nan() {
                    <$bits>::MAX
                } else if bits & SIGN != 0 {
                    bits
                } else {
                    !(bits | SIGN)
                };
                <$key>::from(descending) << 32 | <$key>::from(position)
            }
            fn position(key: $key) -> u32 {
                key as u32
            }
            #[cfg_attr(
                not(any(target_arch = "x86_64", target_arch = "aarch64")),
                expect(unused_variables)
            )]
            fn vector_kernel(
                simd: Simd,
                a: &[Self],
                b: &[Self],
                panels: Option<&Panels>,
                out: &mut [MaybeUninit<Self>],
                n: usize,
                m: usize,
            ) {
                match simd {
                    // SAFETY: `Simd::available` found the instructions.
                    #[cfg(target_arch = "x86_64")]
                    Simd::Avx2 => unsafe { vector::avx2::$module::multiply(a, b, panels, out, n, m) },
                    // SAFETY: as above.
                    #[cfg(target_arch = "x86_64")]
                    Simd::Avx512 => unsafe { vector::avx512::$module::multiply(a, b, panels, out, n, m) },
                    // SAFETY: as above.
                    #[cfg(target_arch = "aarch64")]
                    Simd::Neon => unsafe { vector::neon::$module::multiply(a, b, panels, out, n, m) },
                }
            }
            #[cfg_attr(
                not(any(target_arch = "x86_64", target_arch = "aarch64")),
                expect(unused_variables)
            )]
            fn pack(simd: Simd, b: &[Self], n: usize, m: usize) -> Option<(Box<Panels>, usize)> {
                match simd {
                    // SAFETY: `Simd::available` found the instructions.
                    #[cfg(target_arch = "x86_64")]
                    Simd::Avx2 => unsafe { vector::avx2::$module::pack_all(b, n, m) },
                    // SAFETY: as above.
                    #[cfg(target_arch = "x86_64")]
                    Simd::Avx512 => unsafe { vector::avx512::$module::pack_all(b, n, m) },
                    // SAFETY: as above.
                    #[cfg(target_arch = "aarch64")]
                    Simd::Neon => unsafe { vector::neon::$module::pack_all(b, n, m) },
                }
            }
        }
    )*};
}
impl_float!(f32 => float32, u32, u64; f64 => float64, u64, u128);

fn run<T: Float, M: Matrix<T>>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    dims: MatmulDims,
) -> Result<(), TensorError> {
    run_with(lhs, rhs, output, dims, M::multiply)
}

/// Splits a batch into products and computes each with `multiply`, which is
/// used like `Matrix::multiply`.
fn run_with<T: Element, M: Element, O: Element>(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    dims: MatmulDims,
    multiply: impl Fn(&[T], &[M], &mut [MaybeUninit<O>], usize, usize) -> Result<(), TensorError>,
) -> Result<(), TensorError> {
    let rows = output.rows;
    let a = lhs.data.as_slice::<T>()?;
    let b = rhs.data.as_slice::<M>()?;
    // SAFETY: only initialized values are written below.
    let out = unsafe { output.data.as_uninit_slice::<O>()? };
    if out.is_empty() {
        return Ok(());
    }

    // Lengths of one row. These cannot overflow: the output is not empty, so
    // `k`, `m`, and `rows` are not 0, and validation checked the products.
    let MatmulDims { k, n, m } = dims;
    let (a_len, b_len, out_len) = (k * n, n / M::LEN * m, k * m);

    match (lhs.is_constant, rhs.is_constant) {
        // Stacking the left rows gives one [rows * k, n] × [n, m] product.
        (false, true) => multiply(a, b, out, n, m)?,
        (true, true) => {
            multiply(a, b, &mut out[..out_len], n, m)?;
            for row in 1..rows {
                out.copy_within(..out_len, row * out_len);
            }
        }
        (lhs_constant, false) => {
            for row in 0..rows {
                let a_start = if lhs_constant { 0 } else { row * a_len };
                multiply(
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
    match Simd::best() {
        Some(simd) => T::vector_kernel(simd, a, b, None, out, n, m),
        None => portable_kernel(a, b, out, n, m),
    }
}

/// `kernel` for any CPU.
///
/// Scans `b` in memory order, so the inner loop vectorizes.
fn portable_kernel<A: Element, B: Element, T: Float + From<A> + From<B>>(
    a: &[A],
    b: &[B],
    out: &mut [MaybeUninit<T>],
    n: usize,
    m: usize,
) {
    #[cfg(all(test, target_arch = "aarch64"))]
    arm64::portable();
    for (i, out_row) in out.chunks_exact_mut(m).enumerate() {
        // Writing zeros first also gives the defined result for `n == 0`.
        out_row.fill(MaybeUninit::new(T::default()));
        // SAFETY: every element of `out_row` was initialized just above, and
        // `MaybeUninit<T>` has the same layout as `T`.
        let out_row = unsafe { &mut *(out_row as *mut [MaybeUninit<T>] as *mut [T]) };

        for (p, &x) in a[i * n..(i + 1) * n].iter().enumerate() {
            let x = T::from(x);
            // No shortcut for x == 0: it would hide NaN and infinity in `b`.
            for (y, &z) in out_row.iter_mut().zip(&b[p * m..(p + 1) * m]) {
                *y += x * T::from(z);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrema_preserve_zero_signs() {
        fn check<T: Float>() {
            for x in [-0.0_f64, 0.0] {
                for y in [-0.0_f64, 0.0] {
                    let a = T::from_f64(x);
                    let b = T::from_f64(y);
                    // The reciprocal makes the sign observable via equality.
                    let negative = T::from_f64(f64::NEG_INFINITY);
                    assert_eq!(
                        a.larger(b).recip() == negative,
                        x.is_sign_negative() && y.is_sign_negative()
                    );
                    assert_eq!(
                        a.smaller(b).recip() == negative,
                        x.is_sign_negative() || y.is_sign_negative()
                    );
                }
            }
        }
        check::<f32>();
        check::<f64>();
    }

    /// The portable kernel, and those with vector instructions.
    fn kernels() -> impl Iterator<Item = Option<Simd>> {
        std::iter::once(None).chain(Simd::available().map(Some))
    }

    fn multiply<T: Float>(simd: Option<Simd>, a: &[T], b: &[T], n: usize, m: usize) -> Vec<T> {
        let rows = a.len() / n;
        let mut out = Box::new_uninit_slice(rows * m);
        match simd {
            Some(simd) => T::vector_kernel(simd, a, b, None, &mut out, n, m),
            None => portable_kernel(a, b, &mut out, n, m),
        }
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
        for rows in [1, 2, 11, 12, 13, 14, 15, 16, 17, 18, 24, 31] {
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
            for simd in kernels() {
                let result = multiply(simd, &a, &b, n, m);
                assert_eq!(result, expected, "{simd:?} {rows} {n} {m}");
            }
        }
    }

    /// CI looks for this output, to know that no kernel was left out.
    #[test]
    fn print_available_kernels() {
        let floats: Vec<Simd> = Simd::available().collect();
        let bytes: Vec<bytes::Cpu> = bytes::Cpu::available().collect();
        println!("kernels: {floats:?} {bytes:?}");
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
            let mut results = vec![];
            for simd in kernels() {
                let single: Vec<f32> = (a.chunks_exact(n))
                    .flat_map(|a| multiply(simd, a, &b, n, m))
                    .collect();
                let all = multiply(simd, &a, &b, n, m);
                assert_eq!(all, single, "{simd:?} {rows} {n} {m}");
                if let Some(simd) = simd {
                    let (panels, _) = f32::pack(simd, &b, n, m).unwrap();
                    let mut out = vec![MaybeUninit::new(f32::NAN); rows * m];
                    f32::vector_kernel(simd, &a, &b, Some(&*panels), &mut out, n, m);
                    // SAFETY: all elements were initialized above.
                    let kept: Vec<f32> = out.iter().map(|y| unsafe { y.assume_init() }).collect();
                    assert_eq!(kept, single, "{simd:?} {rows} {n} {m} packed");
                }
                results.push(single);
            }
            // Nor does it matter which vector instructions there are.
            assert!(results[1..].windows(2).all(|pair| pair[0] == pair[1]));
        }
    }
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
