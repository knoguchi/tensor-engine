use crate::{TensorBatch, TensorBatchOutput, TensorError};

/// A device that keeps constant matrices and multiplies row batches by them.
pub trait MatmulAccelerator {
    /// Computes `lhs` times `rhs` into `output`, like the CPU does, and
    /// returns `Ok(true)`. `cache_key` names the contents of the constant
    /// `rhs`: two calls with the same cache_key have the same contents.
    ///
    /// Returns `Ok(false)` if the device does not handle these operands, and
    /// then the CPU computes the product. On error discard the output.
    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError>;

    /// Drops the copy of the constant with `identity`, if the device keeps one. Later calls with the identity
    /// upload the constant again, so an identity must not be used again after it is forgotten.
    fn forget(&mut self, identity: &[u8; 16]);
}
