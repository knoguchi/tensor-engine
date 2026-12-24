use crate::{BufferView, MutableBufferView, TensorDescriptor, TensorError};

/// Input rows that share one dtype and shape.
///
/// The buffer is dense and row-major, except that matrices of `Q8_0` are
/// column-major. It holds one tensor if `is_constant`
/// is true, and `rows` tensors otherwise.
#[derive(Clone, Debug)]
pub struct TensorBatch<'a> {
    /// Type of a single row.
    pub descriptor: TensorDescriptor,
    pub data: BufferView<'a>,
    /// Logical row count, also for a constant.
    pub rows: usize,
    /// The value is common to all rows and stored once.
    pub is_constant: bool,
}

/// Caller-allocated space for `rows` result tensors.
///
/// The contents are unspecified if the operation fails.
#[derive(Debug)]
pub struct TensorBatchOutput<'a> {
    /// Type of a single row.
    pub descriptor: TensorDescriptor,
    pub data: MutableBufferView<'a>,
    pub rows: usize,
}

impl TensorBatch<'_> {
    /// Checks that the buffer has the exact size and alignment.
    pub fn check(&self, name: &str) -> Result<(), TensorError> {
        let stored = if self.is_constant { 1 } else { self.rows };
        let size = self.descriptor.byte_size(stored)?;
        self.data.check(name, size, self.descriptor.dtype.align())
    }
}

impl TensorBatchOutput<'_> {
    /// Checks that the buffer has the exact size and alignment.
    pub fn check(&self, name: &str) -> Result<(), TensorError> {
        let size = self.descriptor.byte_size(self.rows)?;
        self.data.check(name, size, self.descriptor.dtype.align())
    }
}
