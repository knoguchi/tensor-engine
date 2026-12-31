//! Exact integer products and sums. Narrow once at the operator boundary.
use super::*;
use ops::{Rows, for_each_row, products, split};

pub(super) trait Arithmetic: Element {
    fn plus(self, rhs: Self) -> Self;
    fn times(self, rhs: Self) -> Self;
}
trait Integer: Element + Into<i128> {
    fn narrow(x: i128) -> Self;
}

macro_rules! arithmetic {
    ($($t:ty => $wide:ty),*) => {$(
        impl Integer for $t {
            fn narrow(x: i128) -> Self {
                x.clamp(Self::MIN as i128, Self::MAX as i128) as Self
            }
        }

        impl Arithmetic for $t {
            fn plus(self, b: Self) -> Self {
                let value = self as $wide + b as $wide;
                value.clamp(Self::MIN as $wide, Self::MAX as $wide) as Self
            }
            fn times(self, b: Self) -> Self {
                let value = self as $wide * b as $wide;
                value.clamp(Self::MIN as $wide, Self::MAX as $wide) as Self
            }
        }
    )*};
}
arithmetic!(u8 => u16, i8 => i16, u16 => u32, i16 => i32,
            u32 => u64, i32 => i64, u64 => u128, i64 => i128);

macro_rules! floating {
    ($t:ty) => {
        impl Arithmetic for $t {
            fn plus(self, b: Self) -> Self {
                self + b
            }
            fn times(self, b: Self) -> Self {
                self * b
            }
        }
    };
}
floating!(f32);
floating!(f64);

pub(super) fn sum(
    input: &TensorBatch<'_>,
    axis: usize,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn lines<T: Element>(
        x: &TensorBatch<'_>,
        axis: usize,
        out: &mut TensorBatchOutput<'_>,
        sum: impl Fn(&[T], usize, usize) -> T,
    ) -> Result<(), TensorError> {
        let (_, len, inner) = split(&x.descriptor.shape, axis);
        let x = Rows::<T>::new(x)?;
        for_each_row(out, |r, dst| {
            for (i, y) in dst.iter_mut().enumerate() {
                let from = i / inner * len * inner;
                y.write(sum(&x.row(r)[from..from + len * inner], i % inner, inner));
            }
            Ok(())
        })
    }
    fn run<T: Integer>(
        x: &TensorBatch<'_>,
        axis: usize,
        out: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        lines(x, axis, out, |v: &[T], start, step| {
            T::narrow(v.iter().skip(start).step_by(step).map(|&x| x.into()).sum())
        })
    }
    if out.descriptor.dtype == DType::Float32 {
        return lines(input, axis, out, |v: &[f32], start, step| {
            v.iter()
                .skip(start)
                .step_by(step)
                .map(|&x| f64::from(x))
                .sum::<f64>() as f32
        });
    }
    ops::dispatch_integer!(out.descriptor.dtype, run(input, axis, out))
}

fn multiply<T: Integer>(
    a: &[T],
    b: &[T],
    out: &mut [MaybeUninit<T>],
    k: usize,
    n: usize,
) -> Result<(), TensorError> {
    for (index, y) in out.iter_mut().enumerate() {
        // Keep the signed carry above bit 127. Even a full address space
        // of Int64 products fits, including cancellation after overflow.
        let mut low = 0i128;
        let mut high = 0i64;
        for p in 0..k {
            let x = a[index / n * k + p].into();
            let w = b[p * n + index % n].into();
            // Unsigned terms cannot cancel. Once past i128::MAX the
            // result is guaranteed to clamp to u64::MAX.
            if T::DTYPE == DType::UInt64 {
                low = low.saturating_add(x.saturating_mul(w));
            } else {
                let product = x * w;
                let (next, overflow) = low.overflowing_add(product);
                if overflow {
                    high += if product < 0 { -1 } else { 1 };
                }
                low = next;
            }
        }
        y.write(T::narrow(match high.cmp(&0) {
            std::cmp::Ordering::Less => i128::MIN,
            std::cmp::Ordering::Greater => i128::MAX,
            _ => low,
        }));
    }
    Ok(())
}
pub(super) fn matmul(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
    dims: MatmulDims,
) -> Result<(), TensorError> {
    fn run<T: Integer>(
        a: &TensorBatch<'_>,
        b: &TensorBatch<'_>,
        out: &mut TensorBatchOutput<'_>,
        dims: MatmulDims,
    ) -> Result<(), TensorError> {
        run_with(a, b, out, dims, multiply::<T>)
    }
    ops::dispatch_integer!(out.descriptor.dtype, run(a, b, out, dims))
}
pub(super) fn nd(
    a: &TensorBatch<'_>,
    b: &TensorBatch<'_>,
    indices: Option<&TensorBatch<'_>>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Integer>(
        a: &TensorBatch<'_>,
        b: &TensorBatch<'_>,
        indices: Option<&TensorBatch<'_>>,
        out: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        products(a, b, indices, out, multiply::<T>)
    }
    ops::dispatch_integer!(out.descriptor.dtype, run(a, b, indices, out))
}

/// Write two planes of partials. Integers use two's complement, floats
/// store the sum as binary64 and a zero tag. Never round to the input dtype.
pub fn sum_partial(
    input: &TensorBatch<'_>,
    out: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Element>(
        input: &TensorBatch<'_>,
        out: &mut TensorBatchOutput<'_>,
        sum: impl Fn(std::iter::StepBy<std::iter::Skip<std::slice::Iter<'_, T>>>) -> u128,
    ) -> Result<(), TensorError> {
        let x = Rows::<T>::new(input)?;
        for_each_row(out, |r, dst: &mut [MaybeUninit<u64>]| {
            let line = x.row(r);
            let dst_width = dst.len() / 2;
            assert_eq!(dst.len(), dst_width * 2);
            let (lo, hi) = dst.split_at_mut(dst_width);
            for (i, (l, h)) in lo.iter_mut().zip(hi).enumerate() {
                let v = sum(line.iter().skip(i).step_by(dst_width));
                l.write(v as u64);
                h.write((v >> 64) as u64);
            }
            Ok(())
        })
    }
    fn int<T: Integer>(
        input: &TensorBatch<'_>,
        out: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        run::<T>(input, out, |v| v.map(|&x| x.into()).sum::<i128>() as u128)
    }
    match input.descriptor.dtype {
        DType::Float32 => run::<f32>(input, out, |v| {
            v.map(|&x| f64::from(x)).sum::<f64>().to_bits() as u128
        }),
        DType::Float64 => run::<f64>(input, out, |v| v.sum::<f64>().to_bits() as u128),
        t => ops::dispatch_integer!(t, int(input, out)),
    }
}

/// Same-type integer matrix product in bounded K panels. Each row scans
/// a strip of columns in storage order, retaining the carries across panels.
/// Scratch space is independent of K. Narrow only after the final panel.
pub fn matmul_integer_tiled(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    output: &mut TensorBatchOutput<'_>,
    depth: std::num::NonZeroUsize,
) -> Result<(), TensorError> {
    fn run<T: Integer>(
        a: &TensorBatch<'_>,
        b: &TensorBatch<'_>,
        out: &mut TensorBatchOutput<'_>,
        dims: MatmulDims,
        depth: usize,
    ) -> Result<(), TensorError> {
        run_with(a, b, out, dims, |x: &[T], w: &[T], y, k, n| {
            const STRIP: usize = 32;
            for (row, dst) in y.chunks_exact_mut(n).enumerate() {
                for (strip, cols) in dst.chunks_mut(STRIP).enumerate() {
                    let mut low = [0u128; STRIP];
                    let mut high = [0i64; STRIP];
                    for start in (0..k).step_by(depth) {
                        for p in start..start + depth.min(k - start) {
                            let left: i128 = x[row * k + p].into();
                            let first = p * n + strip * STRIP;
                            for (i, &v) in w[first..first + cols.len()].iter().enumerate() {
                                let right: i128 = v.into();
                                let product = (left as u128).wrapping_mul(right as u128);
                                let (next, carry) = low[i].overflowing_add(product);
                                // Only signed products can be negative. UInt64
                                // products can set bit 127 without a sign.
                                let negative = T::DTYPE != DType::UInt64 && product >> 127 != 0;
                                high[i] += i64::from(carry) - i64::from(negative);
                                low[i] = next;
                            }
                        }
                    }
                    for (i, slot) in cols.iter_mut().enumerate() {
                        slot.write(T::narrow(capped_product(low[i], high[i])));
                    }
                }
            }
            Ok(())
        })
    }
    let dims = validate_matmul(lhs, rhs, output)?;
    if lhs.descriptor.dtype.is_float() {
        return Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            "integer panels require integer operands",
        ));
    }
    ops::dispatch_integer!(
        lhs.descriptor.dtype,
        run(lhs, rhs, output, dims, depth.get())
    )
}

/// Clamp a complete signed 192-bit product to the range of the smallest
/// signed primitive that contains every supported integer output type.
#[doc(hidden)]
pub fn capped_product(low: u128, high: i64) -> i128 {
    let lo = low as i128;
    if high == ((lo >> 127) as i64) {
        lo
    } else if high < 0 {
        i128::MIN
    } else {
        i128::MAX
    }
}
