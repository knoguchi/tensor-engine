//! Immutable sparse weights and resident dense operands.
use super::{Device, GraphBuffer, driver_error, error, overflow, to_u32};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use tensor_engine_core::{
    ErrorCode, TensorError,
    sparse::{Csr, product_len},
};

/// A canonical Float32 CSR matrix on a single device stream.
pub struct SparseMatrix {
    rows: usize,
    cols: usize,
    offsets: CudaSlice<u32>,
    indices: CudaSlice<u32>,
    values: CudaSlice<f32>,
    bytes: usize,
}

impl SparseMatrix {
    /// Logical CSR bytes, excluding allocator padding and empty-array sentinels.
    pub fn storage_bytes(&self) -> usize {
        self.bytes
    }
}

impl Device {
    /// Upload once for repeated products. Convert COO with `Coo::to_csr` first.
    pub fn upload_csr(&mut self, a: &Csr) -> Result<SparseMatrix, TensorError> {
        let matrix = SparseMatrix {
            rows: a.rows(),
            cols: a.cols(),
            offsets: self.upload_values(a.offsets())?,
            indices: self.upload_values(a.indices())?,
            values: self.upload_values(a.values())?,
            bytes: a.storage_bytes(),
        };
        self.stream
            .synchronize()
            .map_err(|e| driver_error("upload CSR", &e))?;
        Ok(matrix)
    }

    /// Enqueue CSR `[M, K]` times a row-major Float32 `[K, width]` buffer.
    /// The result stays on the device and can be used as another dense operand.
    pub fn sparse_matmul(
        &mut self,
        a: &SparseMatrix,
        rhs: &GraphBuffer,
        width: usize,
    ) -> Result<GraphBuffer, TensorError> {
        if !Arc::ptr_eq(a.offsets.stream(), &self.stream)
            || !rhs.is_on(self)
            || !rhs.byte_len().is_multiple_of(size_of::<f32>())
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid sparse product operands",
            ));
        }
        let len = product_len(a.rows, a.cols, rhs.byte_len() / size_of::<f32>(), width)?;
        let mut out = GraphBuffer::uninit(
            &self.stream,
            len.checked_mul(size_of::<f32>()).ok_or_else(overflow)?,
        )?;
        let rows = to_u32(a.rows)?;
        let n = to_u32(width)?;
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(4), n.div_ceil(32).min(65535), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.sparse_f32);
        launch
            .arg(&a.offsets)
            .arg(&a.indices)
            .arg(&a.values)
            .arg(rhs.values())
            .arg(out.values_mut())
            .arg(&rows)
            .arg(&n);
        // SAFETY: Csr validates offsets and indices, product_len validates both
        // dense extents. Each output is written once, including empty rows.
        unsafe { launch.launch(config) }.map_err(|e| driver_error("CSR product", &e))?;
        Ok(out)
    }
}
