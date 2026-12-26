//! Unary elementwise operators and `fill` on the device, as
//! `tensor_engine_cpu::ops::exp`, `sqrt`, `reciprocal` and `fill` compute them.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, require_dtype, stored_rows};
use crate::{Device, driver_error, error, to_u32};

const THREADS: u32 = 256;

/// A unary operator on `Float32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Exp,
    Sqrt,
    Reciprocal,
}

impl Unary {
    /// The code that `unary_f32` takes.
    fn code(self) -> u32 {
        match self {
            Self::Exp => 0,
            Self::Sqrt => 1,
            Self::Reciprocal => 2,
        }
    }
}

impl Device {
    /// Applies `op` to each element of `input` into `output`, which has the
    /// same shape. Only `Float32` is supported.
    pub fn unary(
        &self,
        op: Unary,
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out = self.unary_dev(op, &value, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// Sets every element of `output` to `value`, which is rounded to `Float32`.
    pub fn fill(&self, value: f64, output: &mut TensorBatchOutput<'_>) -> Result<(), TensorError> {
        let out = self.fill_dev(value, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// `unary` on device values, for `rows` rows of `desc`.
    pub(crate) fn unary_dev(
        &self,
        op: Unary,
        input: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "unary operator")?;
        if desc.shape != input.desc.shape {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        let rows = stored_rows(rows, shared);
        let per_row: usize = desc.shape.iter().product();
        let total = per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let total_u64 = total as u64;
        let code = op.code();
        let per_row_u64 = per_row as u64;
        let in_row = input.row_elements();
        let mut builder = self.stream.launch_builder(&self.unary_f32);
        builder
            .arg(&*input.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&code)
            .arg(&per_row_u64)
            .arg(&in_row);
        // SAFETY: the arguments match the parameters of `unary_f32`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `fill` as a device value, for `rows` rows of `desc`.
    pub(crate) fn fill_dev(
        &self,
        value: f64,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "fill")?;
        let rows = stored_rows(rows, shared);
        let per_row: usize = desc.shape.iter().product();
        let total = per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let total_u64 = total as u64;
        let value = value as f32;
        let mut builder = self.stream.launch_builder(&self.fill_f32);
        builder.arg(&*out.buf).arg(&total_u64).arg(&value);
        // SAFETY: the arguments match the parameters of `fill_f32`, and the
        // grid covers every output element, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }
}

/// One thread per element. The grid is one-dimensional, so the count must fit in 32 bits.
pub(crate) fn launch_config(total: usize) -> Result<LaunchConfig, TensorError> {
    let blocks = to_u32(total)?.div_ceil(THREADS).max(1);
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}
