//! Software reference for arithmetic with 16-bit floating results.
use tensor_engine_core::{
    Element, TensorError,
    native_half::{Accumulation, HalfOp},
};

/// Compute on two Float16 or two BFloat16 buffers. Every product rounds
/// before addition, even when the accumulator uses Float32.
pub fn compute<T>(op: HalfOp, lhs: &[T], rhs: &[T]) -> Result<Vec<T>, TensorError>
where
    T: Element + From<f32> + Into<f32> + Copy,
{
    let len = op.output_len(T::ENCODING, size_of_val(lhs), size_of_val(rhs))?;
    let mut output = Vec::with_capacity(len);
    let mut map = |f: fn(f32, f32) -> f32| {
        output.extend(
            lhs.iter()
                .zip(rhs)
                .map(|(&a, &b)| T::from(f(a.into(), b.into()))),
        );
    };
    match op {
        HalfOp::Add => map(|a, b| a + b),
        HalfOp::Sub => map(|a, b| a - b),
        HalfOp::Mul => map(|a, b| a * b),
        HalfOp::MatMul {
            k, n, accumulation, ..
        } => {
            for row in lhs.chunks_exact(k) {
                for col in 0..n {
                    let mut sum = 0f32;
                    for (i, &a) in row.iter().enumerate() {
                        let product = T::from(a.into() * rhs[i * n + col].into());
                        sum += product.into();
                        if accumulation == Accumulation::Native {
                            sum = T::from(sum).into();
                        }
                    }
                    output.push(T::from(sum));
                }
            }
        }
    }
    Ok(output)
}
