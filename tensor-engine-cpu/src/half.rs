//! Storage-only half formats. Widen on load so neither input needs a full
//! Float32 scratch copy. Both the accumulator and destination are Float32.

use std::mem::MaybeUninit;
use tensor_engine_core::{
    BFloat16, DType, Element, Encoding, Float16, MatmulDims, TensorBatch, TensorBatchOutput,
    TensorError,
};

use crate::{ops, portable_kernel, run_with};

fn multiply<A: Element, B: Element>(
    a: &[A],
    b: &[B],
    out: &mut [MaybeUninit<f32>],
    n: usize,
    m: usize,
) -> Result<(), TensorError>
where
    f32: From<A> + From<B>,
{
    portable_kernel(a, b, out, n, m);
    Ok(())
}

pub(super) fn product(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    selection: Option<&TensorBatch<'_>>,
    output: &mut TensorBatchOutput<'_>,
    dims: Option<MatmulDims>,
) -> Result<(), TensorError> {
    macro_rules! dispatch {
        ($encoding:expr, $ty:ident, $body:expr) => {
            match $encoding {
                Encoding::Float16 => {
                    type $ty = Float16;
                    $body
                }
                Encoding::BFloat16 => {
                    type $ty = BFloat16;
                    $body
                }
                Encoding::Plain => {
                    type $ty = f32;
                    $body
                }
                _ => Err(ops::unsupported(DType::Float32)),
            }
        };
    }
    if lhs.descriptor.dtype != DType::Float32
        || rhs.descriptor.dtype != DType::Float32
        || output.descriptor.plain() != Some(DType::Float32)
    {
        return Err(ops::unsupported(output.descriptor.dtype));
    }
    dispatch!(
        lhs.descriptor.encoding,
        A,
        dispatch!(
            rhs.descriptor.encoding,
            B,
            match dims {
                Some(dims) => run_with(lhs, rhs, output, dims, multiply::<A, B>),
                None => ops::products(lhs, rhs, selection, output, multiply::<A, B>),
            }
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_engine_core::{BufferView, MutableBufferView, TensorDescriptor};

    fn batch<'a, T: Element>(shape: &[usize], data: &'a [T], shared: bool) -> TensorBatch<'a> {
        TensorBatch {
            descriptor: TensorDescriptor::encoded(T::DTYPE, T::ENCODING, shape),
            rows: 2,
            is_constant: shared,
            data: BufferView::from_slice(data),
        }
    }

    fn destination<'a>(shape: &[usize], data: &'a mut [f32]) -> TensorBatchOutput<'a> {
        TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            rows: 2,
            data: MutableBufferView::from_slice(data),
        }
    }

    #[test]
    fn products_accumulate_in_float32() {
        fn check<A: Element + From<f32>, B: Element + From<f32>>() {
            // A half accumulator loses the middle term of the first dot.
            let x = [4096., 1., -4096., 0., 2., 3.].map(A::from);
            let w = [1., 1., 1.].map(B::from);
            let mut y = [f32::NAN; 2];
            crate::matmul(
                &batch(&[3], &x, false),
                &batch(&[3, 1], &w, true),
                &mut destination(&[1], &mut y),
            )
            .unwrap();
            assert_eq!(y, [1., 5.]);
        }
        check::<f32, Float16>();
        check::<f32, BFloat16>();
        check::<Float16, f32>();
        check::<BFloat16, f32>();
        check::<Float16, Float16>();
        check::<Float16, BFloat16>();
        check::<BFloat16, Float16>();
        check::<BFloat16, BFloat16>();
    }

    #[test]
    fn mixed_storage_broadcasts_across_axes_and_logical_rows() {
        let x = [1., 2., 3., 4.].map(Float16::from);
        let w = [1., 0., 0., 1., 1., 1., 2., 0., 0., 2., 2., 2.].map(BFloat16::from);
        let mut y = [f32::NAN; 12];
        ops::matmul_nd(
            &batch(&[2, 1, 1, 2], &x, true),
            &batch(&[3, 2, 1], &w, false),
            None,
            &mut destination(&[2, 3, 1, 1], &mut y),
        )
        .unwrap();
        assert_eq!(y, [1., 2., 3., 3., 4., 7., 2., 4., 6., 6., 8., 14.]);
    }

    #[test]
    fn selected_plain_bank_uses_half_left_input() {
        let x = [1., 2., 3., 4.].map(BFloat16::from);
        let mut y = [f32::NAN; 4];
        ops::matmul_nd(
            &batch(&[2, 1, 2], &x, true),
            &batch(&[2, 2, 1], &[1f32, 0., 0., 1.], true),
            Some(&batch(&[2], &[0u32, 1, 1, 0], false)),
            &mut destination(&[2, 1, 1], &mut y),
        )
        .unwrap();
        assert_eq!(y, [1., 4., 2., 3.]);
    }

    #[test]
    fn expansion_preserves_special_values_and_broadcasts() {
        fn check<T: Element + From<f32>>() {
            let x = [-0., f32::INFINITY, f32::NEG_INFINITY, f32::NAN].map(T::from);
            let mut y = [0.; 8];
            ops::dequantize(&batch(&[4], &x, true), &mut destination(&[4], &mut y)).unwrap();
            for row in y.chunks_exact(4) {
                assert_eq!(row[0].to_bits(), (-0f32).to_bits());
                assert_eq!(row[1], f32::INFINITY);
                assert_eq!(row[2], f32::NEG_INFINITY);
                assert!(row[3].is_nan());
            }
        }
        check::<Float16>();
        check::<BFloat16>();
    }
}
