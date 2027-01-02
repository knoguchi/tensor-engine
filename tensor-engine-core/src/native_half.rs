//! Direct arithmetic with matching 16-bit floating inputs and output.
use crate::{Encoding, ErrorCode, TensorError};

/// Precision of the running sum after each separately rounded 16-bit product.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Accumulation {
    /// Round the running sum to the operand format after each addition.
    Native,
    /// Keep the running sum in Float32 until the final 16-bit store.
    Float32,
}

/// Arithmetic on two nonempty contiguous buffers of Float16 or BFloat16.
/// Elementwise operations require equal lengths. Matrices are row-major.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HalfOp {
    Add,
    Sub,
    Mul,
    /// Multiply `[m, k] × [k, n]`, accumulating in increasing inner index order.
    MatMul {
        m: usize,
        k: usize,
        n: usize,
        accumulation: Accumulation,
    },
}

impl HalfOp {
    /// Validate both input byte counts and return the output element count.
    /// All three buffers must fit the backend's 32-bit element indexing.
    pub fn output_len(
        self,
        encoding: Encoding,
        lhs_bytes: usize,
        rhs_bytes: usize,
    ) -> Result<usize, TensorError> {
        if !matches!(encoding, Encoding::Float16 | Encoding::BFloat16) {
            return Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                "expected Float16 or BFloat16",
            ));
        }
        let count = |rows: usize, cols: usize| {
            if rows == 0 || cols == 0 {
                return Err(TensorError::new(
                    ErrorCode::ShapeMismatch,
                    "half arithmetic requires nonempty operands",
                ));
            }
            rows.checked_mul(cols)
                .filter(|&len| len <= u32::MAX as usize && len <= isize::MAX as usize / 2)
                .ok_or_else(|| {
                    TensorError::new(ErrorCode::SizeOverflow, "half buffer size overflow")
                })
        };
        let (lhs, rhs, out) = match self {
            Self::MatMul { m, k, n, .. } => (count(m, k)?, count(k, n)?, count(m, n)?),
            _ => {
                let len = count(1, lhs_bytes / 2)?;
                (len, len, len)
            }
        };
        if lhs_bytes != lhs * 2 || rhs_bytes != rhs * 2 {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "half operand byte count does not match the operation",
            ));
        }
        Ok(out)
    }
}
