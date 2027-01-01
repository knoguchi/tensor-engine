//! Immutable CSR weights and a resident row-major dense product.
use super::{Device, GraphBuffer, error, overflow, to_u32};
use tensor_engine_core::{
    BufferView, ErrorCode, TensorError,
    sparse::{Csr, product_len},
};
use tensor_engine_runtime::Device as Backend;

/// A Float32 CSR matrix owned by one Metal command queue.
pub struct SparseMatrix {
    rows: usize,
    cols: usize,
    offsets: GraphBuffer,
    indices: GraphBuffer,
    values: GraphBuffer,
}

impl SparseMatrix {
    /// Logical CSR bytes, excluding Metal allocation padding and pool capacity.
    pub fn storage_bytes(&self) -> usize {
        self.offsets.len + self.indices.len + self.values.len
    }
}

impl Device {
    /// Upload validated CSR data once. Convert COO to CSR before uploading.
    pub fn upload_csr(&mut self, a: &Csr) -> Result<SparseMatrix, TensorError> {
        Ok(SparseMatrix {
            rows: a.rows(),
            cols: a.cols(),
            offsets: Backend::upload(self, BufferView::from_slice(a.offsets()))?,
            indices: Backend::upload(self, BufferView::from_slice(a.indices()))?,
            values: Backend::upload(self, BufferView::from_slice(a.values()))?,
        })
    }

    /// Enqueue `[M, K]` CSR times a dense `[K, width]` row-major Float32 buffer.
    /// The `[M, width]` result stays on this queue for another operation or download.
    pub fn sparse_matmul(
        &mut self,
        a: &SparseMatrix,
        rhs: &GraphBuffer,
        width: usize,
    ) -> Result<GraphBuffer, TensorError> {
        if !self.pool.same_queue(&a.offsets.pool)
            || !self.pool.same_queue(&rhs.pool)
            || !rhs.buffer.offset.is_multiple_of(size_of::<f32>())
            || !rhs.len.is_multiple_of(size_of::<f32>())
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal sparse product operands",
            ));
        }
        let count = product_len(a.rows, a.cols, rhs.len / size_of::<f32>(), width)?;
        let stride = to_u32(width)?;
        let out = self.graph_buffer(count.checked_mul(size_of::<f32>()).ok_or_else(overflow)?)?;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.sparse_matmul,
                &[
                    &a.offsets.buffer,
                    &a.indices.buffer,
                    &a.values.buffer,
                    &rhs.buffer,
                    &out.buffer,
                ],
                &stride,
                [width, a.rows, 1],
            );
            Ok(())
        })?;
        Ok(out)
    }
}
