use crate::{BufferView, MutableBufferView, TensorDescriptor};

/// Input rows that share one dtype and shape.
///
/// The buffer is dense and row-major. It holds one tensor if `is_constant`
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
