//! Elementwise operators on the device, with the broadcasting of
//! `tensor_engine_cpu::ops::add` and `mul`.

use cudarc::driver::PushKernelArg;
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, U32x8, U64x8, require_dtype, stored_rows};
use crate::unary::launch_config;
use crate::{Device, driver_error, error};

/// Most dimensions that an elementwise operator takes.
const MAX_RANK: usize = 8;

/// An elementwise operator with two operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elementwise {
    Add,
    Mul,
}

impl Elementwise {
    /// The code that `binary_f32` takes.
    fn code(self) -> u32 {
        match self {
            Self::Add => 0,
            Self::Mul => 1,
        }
    }
}

impl Device {
    /// Computes `lhs` and `rhs` elementwise into `output`, for each row, as
    /// `tensor_engine_cpu::ops::add` or `mul` does. Only `Float32` is supported.
    pub fn elementwise(
        &self,
        op: Elementwise,
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let a = self.upload_batch(lhs)?;
        let b = self.upload_batch(rhs)?;
        let out = self.elementwise_dev(op, &a, &b, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// `elementwise` on device values, for `rows` rows of `desc`.
    pub(crate) fn elementwise_dev(
        &self,
        op: Elementwise,
        lhs: &DevValue,
        rhs: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "elementwise")?;
        let rows = stored_rows(rows, shared);
        let shape = &desc.shape;
        if shape.len() > MAX_RANK {
            return Err(error(
                ErrorCode::UnsupportedRank,
                format!("elementwise takes at most {MAX_RANK} dimensions"),
            ));
        }
        let per_row: usize = shape.iter().product();
        let total = per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let a_strides = broadcast_strides(&lhs.desc.shape, shape)?;
        let b_strides = broadcast_strides(&rhs.desc.shape, shape)?;
        let dims = U32x8::from_usize(shape)?;
        let a_strides = U64x8::from_u64(&a_strides)?;
        let b_strides = U64x8::from_u64(&b_strides)?;

        let total_u64 = total as u64;
        let code = op.code();
        let rank_u32 = shape.len() as u32;
        let per_row_u64 = per_row as u64;
        let a_row = lhs.row_elements();
        let b_row = rhs.row_elements();
        let mut builder = self.stream.launch_builder(&self.binary_f32);
        builder
            .arg(&*lhs.buf)
            .arg(&*rhs.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&code)
            .arg(&rank_u32)
            .arg(&dims)
            .arg(&a_strides)
            .arg(&b_strides)
            .arg(&per_row_u64)
            .arg(&a_row)
            .arg(&b_row);
        // SAFETY: the arguments match the parameters of `binary_f32`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }
}

/// Element steps of a dense operand along the axes of the result `shape`.
/// An operand dimension of size 1 gets step 0, so it broadcasts.
pub(crate) fn broadcast_strides(
    operand: &[usize],
    shape: &[usize],
) -> Result<Vec<u64>, TensorError> {
    if operand.len() > shape.len() {
        return Err(error(
            ErrorCode::ShapeMismatch,
            "operand has more dimensions than the result",
        ));
    }
    let offset = shape.len() - operand.len();
    let mut strides = vec![0u64; shape.len()];
    let mut stride = 1u64;
    for (axis, &dim) in operand.iter().enumerate().rev() {
        let result_dim = shape[axis + offset];
        if dim == result_dim {
            strides[axis + offset] = stride;
        } else if dim != 1 {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "operand does not broadcast to the result",
            ));
        }
        stride = stride.saturating_mul(dim as u64);
    }
    Ok(strides)
}
