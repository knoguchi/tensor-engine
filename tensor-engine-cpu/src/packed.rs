use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorError, validate_matmul,
};

use crate::vector::{self, Panels, Simd};
use crate::{Float, run_with};

/// A copy of a constant matrix in the order in which [`matmul_packed`] reads it.
///
/// [`matmul`](crate::matmul) makes such a copy in each call with enough rows.
/// Keep one to save that time. It takes about as much memory as the matrix.
#[derive(Debug)]
pub struct PackedMatrix {
    dtype: DType,
    n: usize,
    m: usize,
    simd: Simd,
    panels: Box<Panels>,
    bytes: usize,
}

impl PackedMatrix {
    /// The number of left rows from which on a product uses the copy.
    pub const MIN_ROWS: usize = vector::MIN_PACKED_ROWS;

    /// Host panel capacity in bytes, including padding.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Copies a constant `Float32` or `Float64` matrix.
    ///
    /// Returns `None` if a copy does not help or there is no memory for it. Use
    /// [`matmul`](crate::matmul) then.
    pub fn new(matrix: &TensorBatch<'_>) -> Option<Self> {
        fn pack<T: Float>(simd: Simd, matrix: &TensorBatch<'_>) -> Option<(Box<Panels>, usize)> {
            let &[n, m] = &matrix.descriptor.shape[..] else {
                return None;
            };
            T::pack(simd, matrix.data.as_slice::<T>().ok()?, n, m)
        }
        let &[n, m] = &matrix.descriptor.shape[..] else {
            return None;
        };
        if !matrix.is_constant || n == 0 || m == 0 || matrix.check("matrix").is_err() {
            return None;
        }
        let simd = Simd::best()?;
        let dtype = matrix.descriptor.plain()?;
        let (panels, bytes) = match dtype {
            DType::Float32 => pack::<f32>(simd, matrix)?,
            DType::Float64 => pack::<f64>(simd, matrix)?,
            _ => return None,
        };
        Some(Self {
            dtype,
            n,
            m,
            simd,
            panels,
            bytes,
        })
    }
}

/// Like [`matmul`](crate::matmul), with the same result to the last bit.
///
/// `packed` must be a copy of the constant `rhs`. Its type and shape are
/// checked, but not its contents.
pub fn matmul_packed(
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    packed: &PackedMatrix,
    output: &mut TensorBatchOutput<'_>,
) -> Result<(), TensorError> {
    fn run<T: Float>(
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        packed: &PackedMatrix,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let dims = validate_matmul(lhs, rhs, output)?;
        run_with::<T, T, T>(lhs, rhs, output, dims, |a, b, out, n, m| {
            T::vector_kernel(packed.simd, a, b, Some(&*packed.panels), out, n, m);
            Ok(())
        })
    }
    if !rhs.is_constant
        || rhs.descriptor.plain() != Some(packed.dtype)
        || rhs.descriptor.shape[..] != [packed.n, packed.m]
    {
        return Err(TensorError::new(
            ErrorCode::InputMismatch,
            format!(
                "{:?} is not the packed {:?} matrix of shape {:?}",
                rhs.descriptor,
                packed.dtype,
                [packed.n, packed.m]
            ),
        ));
    }
    // The packed SIMD path expects an unpacked left operand. Keep the
    // original right matrix for mixed storage without expanding the left.
    if lhs.descriptor.encoding.is_half() {
        return crate::matmul(lhs, rhs, output);
    }
    match packed.dtype {
        DType::Float64 => run::<f64>(lhs, rhs, packed, output),
        _ => run::<f32>(lhs, rhs, packed, output),
    }
}
