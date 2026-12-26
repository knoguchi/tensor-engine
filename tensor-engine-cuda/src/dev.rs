//! Values in device memory. The operators of this crate take and return
//! them, so a graph keeps its intermediate results on the device. The host
//! API copies its operands in and its results out.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, DeviceRepr};
use tensor_engine_core::{
    DType, ErrorCode, Q8Block, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::{Device, driver_error, error};

/// A tensor in device memory: its bytes, its type, and its rows.
///
/// `rows` is the number of rows that are stored, which is 1 for a shared
/// value. A shared value has the same elements for every row of the
/// computation, as a constant input has.
#[derive(Clone)]
pub(crate) struct DevValue {
    pub(crate) buf: Arc<CudaSlice<u8>>,
    pub(crate) desc: TensorDescriptor,
    pub(crate) rows: usize,
    pub(crate) shared: bool,
}

impl DevValue {
    /// Elements of one row, as the kernels index them: 0 for a shared value, so
    /// that every row reads the same elements.
    pub(crate) fn row_elements(&self) -> u64 {
        if self.shared {
            0
        } else {
            self.desc.shape.iter().product::<usize>() as u64
        }
    }

    /// Bytes stored in `buf`.
    pub(crate) fn byte_len(&self) -> Result<usize, TensorError> {
        self.desc.byte_size(self.rows)
    }
}

/// Stored rows of a value with `rows` rows, and whether it is shared.
pub(crate) fn stored_rows(rows: usize, shared: bool) -> usize {
    if shared { 1 } else { rows }
}

impl Device {
    /// Copies a host operand to the device.
    pub(crate) fn upload_batch(&self, batch: &TensorBatch<'_>) -> Result<DevValue, TensorError> {
        batch.check("operand")?;
        let bytes = crate::view::input_bytes(batch)?;
        let buf = self.upload_values(bytes)?;
        Ok(DevValue {
            buf: Arc::new(buf),
            desc: batch.descriptor.clone(),
            rows: stored_rows(batch.rows, batch.is_constant),
            shared: batch.is_constant,
        })
    }

    /// Keeps the buffer of `value` for later values, when no other value holds
    /// it. The device runs on one stream, so a later value can take the buffer
    /// as soon as the kernels that read it have been queued.
    pub(crate) fn recycle(&self, value: DevValue) {
        const MAX_POOLED: usize = 1024;
        if self.capturing.get() {
            return;
        }
        if let Ok(buf) = Arc::try_unwrap(value.buf) {
            let mut pool = self.pool.borrow_mut();
            if pool.len() < MAX_POOLED {
                pool.push(buf);
            }
        }
    }

    /// Allocates a value of `desc` with `rows` rows, from the pool when it can.
    pub(crate) fn alloc_value(
        &self,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        let stored = stored_rows(rows, shared);
        let bytes = desc.byte_size(stored)?.max(1);
        let reused = {
            let mut pool = self.pool.borrow_mut();
            if self.capturing.get() {
                // A captured run takes its own memory, freed by the graph.
                None
            } else {
                // The smallest buffer that fits, not much bigger than the value.
                let best = pool
                    .iter()
                    .enumerate()
                    .filter(|(_, slice)| slice.len() >= bytes && slice.len() <= 2 * bytes + 4096)
                    .min_by_key(|(_, slice)| slice.len())
                    .map(|(index, _)| index);
                best.map(|index| pool.swap_remove(index))
            }
        };
        let buf = match reused {
            Some(buf) => buf,
            // SAFETY: every kernel that fills a value writes each of its bytes
            // before the value is read, and an error discards it unread, so the
            // memory need not be zeroed.
            None => unsafe { self.stream.alloc::<u8>(bytes) }
                .map_err(|e| driver_error("allocate a value", &e))?,
        };
        Ok(DevValue {
            buf: Arc::new(buf),
            desc: desc.clone(),
            rows: stored,
            shared,
        })
    }

    /// Copies a value to the host and stores it in `output`. A shared value is
    /// repeated for every row of `output`, as the CPU does for an output.
    pub(crate) fn download_to(
        &self,
        value: &DevValue,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        if value.desc != output.descriptor {
            return Err(error(
                ErrorCode::OutputMismatch,
                format!(
                    "output is {:?}, expected {:?}",
                    output.descriptor, value.desc
                ),
            ));
        }
        let stored = value.byte_len()?;
        let bytes = self
            .stream
            .clone_dtoh(&*value.buf)
            .map_err(|e| driver_error("copy the result", &e))?;
        let bytes = &bytes[..stored];
        if value.shared {
            let mut repeated = Vec::with_capacity(stored * output.rows);
            for _ in 0..output.rows {
                repeated.extend_from_slice(bytes);
            }
            crate::view::write_bytes(output, &repeated)
        } else {
            crate::view::write_bytes(output, bytes)
        }
    }
}

/// The element type check that the device operators share.
pub(crate) fn require_dtype(
    desc: &TensorDescriptor,
    allowed: &[DType],
    what: &str,
) -> Result<(), TensorError> {
    if allowed.contains(&desc.dtype) {
        Ok(())
    } else {
        Err(error(
            ErrorCode::UnsupportedDType,
            format!("{what} does not support {:?}", desc.dtype),
        ))
    }
}

/// Size of a `Q8_0` block in bytes, as the kernels read it.
pub(crate) const Q8_BLOCK_BYTES: usize = std::mem::size_of::<Q8Block>();

/// Up to eight `u32` numbers, passed to a kernel by value. Kernels read them
/// as `U32x8` in `matmul.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct U32x8 {
    v: [u32; 8],
}

/// Up to eight `u64` numbers, passed to a kernel by value. Kernels read them
/// as `U64x8` in `matmul.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct U64x8 {
    v: [u64; 8],
}

// SAFETY: both are `repr(C)` arrays of plain integers, which kernels take by value.
unsafe impl DeviceRepr for U32x8 {}
// SAFETY: as above.
unsafe impl DeviceRepr for U64x8 {}

/// Most dimensions of a shape or batch that the kernels take.
const MAX_ARGUMENT_RANK: usize = 8;

impl U32x8 {
    pub(crate) fn from_usize(values: &[usize]) -> Result<Self, TensorError> {
        if values.len() > MAX_ARGUMENT_RANK {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "more than eight dimensions",
            ));
        }
        let mut v = [0u32; 8];
        for (slot, &value) in v.iter_mut().zip(values) {
            *slot = u32::try_from(value)
                .map_err(|_| error(ErrorCode::SizeOverflow, "a dimension is too large"))?;
        }
        Ok(Self { v })
    }
}

impl U64x8 {
    pub(crate) fn from_usize(values: &[usize]) -> Result<Self, TensorError> {
        let converted: Vec<u64> = values.iter().map(|&value| value as u64).collect();
        Self::from_u64(&converted)
    }

    pub(crate) fn from_u64(values: &[u64]) -> Result<Self, TensorError> {
        if values.len() > MAX_ARGUMENT_RANK {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "more than eight dimensions",
            ));
        }
        let mut v = [0u64; 8];
        v[..values.len()].copy_from_slice(values);
        Ok(Self { v })
    }
}
