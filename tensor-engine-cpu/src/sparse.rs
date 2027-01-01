//! Sparse left operands with dense row-major Float32 right operands.
use tensor_engine_core::{TensorError, sparse::Csr};

/// Compute `[rows, cols] × [cols, width]` without expanding the sparse matrix.
/// Omitted coordinates skip the multiply. An empty row produces zeros.
pub fn matmul(lhs: &Csr, rhs: &[f32], width: usize) -> Result<Vec<f32>, TensorError> {
    let mut output = vec![0.; lhs.product_len(rhs.len(), width)?];
    for (row, range) in output.chunks_exact_mut(width).zip(lhs.offsets().windows(2)) {
        for i in range[0] as usize..range[1] as usize {
            let start = lhs.indices()[i] as usize * width;
            let a = lhs.values()[i];
            for (out, &b) in row.iter_mut().zip(&rhs[start..start + width]) {
                *out = a.mul_add(b, *out);
            }
        }
    }
    Ok(output)
}
