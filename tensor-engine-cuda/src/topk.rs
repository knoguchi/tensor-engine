//! `dequantize` of `Int8` and `Q8_0`, and the largest elements along the last
//! axis, on the device, as `tensor_engine_cpu::ops` computes them.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, Q8_BLOCK_BYTES, require_dtype, stored_rows};
use crate::unary::launch_config;
use crate::{Device, driver_error, error};

/// The largest `k` that the top-k operators take, which the kernel holds in registers.
pub const MAX_TOP_K: usize = 64;

/// Values in a `Q8_0` block.
const GROUP: usize = 32;

impl Device {
    /// Converts each element of `input` to `Float32` in `output`, which has the
    /// same shape. `input` is `Int8`, or `Q8_0` for matrices.
    pub fn dequantize(
        &self,
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out = self.dequantize_dev(&value, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// The largest elements of each line along the last axis of `input`, in
    /// the order of `ops::top_k_values`. `values` has the shape of the input
    /// except for the last axis, which has `k`.
    pub fn top_k_values(
        &self,
        input: &TensorBatch<'_>,
        values: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let (out, _) = self.top_k_dev(&value, &values.descriptor, values.rows, false)?;
        self.download_to(&out, values)
    }

    /// The positions of the elements that `top_k_values` takes. The positions
    /// are `UInt32`.
    pub fn top_k_indices(
        &self,
        input: &TensorBatch<'_>,
        indices: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let (_, positions) = self.top_k_dev(&value, &indices.descriptor, indices.rows, false)?;
        self.download_to(&positions, indices)
    }

    /// `dequantize` on a device value, for `rows` rows of `desc`.
    pub(crate) fn dequantize_dev(
        &self,
        input: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "dequantize")?;
        if desc.shape != input.desc.shape {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        let rows = stored_rows(rows, shared);
        let per_row: usize = desc.shape.iter().product();
        let total = self.total(per_row, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        match input.desc.dtype {
            DType::Int8 => {
                let total_u64 = total as u64;
                let per_row_u64 = per_row as u64;
                let in_row = input.row_elements();
                let mut builder = self.stream.launch_builder(&self.dequantize_i8);
                builder
                    .arg(&*input.buf)
                    .arg(&*out.buf)
                    .arg(&total_u64)
                    .arg(&per_row_u64)
                    .arg(&in_row);
                // SAFETY: the arguments match the parameters of `dequantize_i8`, and
                // the grid covers every output element, which the kernel checks again.
                unsafe { builder.launch(launch_config(total)?) }
                    .map_err(|e| driver_error("launch the kernel", &e))?;
            }
            DType::Q8_0 => {
                let shape = &input.desc.shape;
                if shape.len() < 2 {
                    return Err(error(ErrorCode::ShapeMismatch, "dequantize needs matrices"));
                }
                let (n, m) = (shape[shape.len() - 2], shape[shape.len() - 1]);
                if n % GROUP != 0 {
                    return Err(error(
                        ErrorCode::ShapeMismatch,
                        "Q8_0 matrices need rows of 32 values",
                    ));
                }
                let blocks = n / GROUP;
                let mat_bytes = (m * blocks * Q8_BLOCK_BYTES) as u64;
                let in_row = if input.shared {
                    0
                } else {
                    (per_row / GROUP * Q8_BLOCK_BYTES) as u64
                };
                let total_u64 = total as u64;
                let per_row_u64 = per_row as u64;
                let (n_u64, m_u64, blocks_u64) = (n as u64, m as u64, blocks as u64);
                let mut builder = self.stream.launch_builder(&self.dequantize_q8);
                builder
                    .arg(&*input.buf)
                    .arg(&*out.buf)
                    .arg(&total_u64)
                    .arg(&per_row_u64)
                    .arg(&in_row)
                    .arg(&n_u64)
                    .arg(&m_u64)
                    .arg(&blocks_u64)
                    .arg(&mat_bytes);
                // SAFETY: the arguments match the parameters of `dequantize_q8`, and
                // the grid covers every output element, which the kernel checks again.
                unsafe { builder.launch(launch_config(total)?) }
                    .map_err(|e| driver_error("launch the kernel", &e))?;
            }
            other => {
                return Err(error(
                    ErrorCode::UnsupportedDType,
                    format!("dequantize does not support {other:?}"),
                ));
            }
        }
        Ok(out)
    }

    /// Top-k on a device value. Returns the values, and the positions as a
    /// `UInt32` value of the same shape, for `rows` rows of `desc`.
    pub(crate) fn top_k_dev(
        &self,
        input: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<(DevValue, DevValue), TensorError> {
        require_dtype(&input.desc, &[DType::Float32], "top_k")?;
        let shape = &input.desc.shape;
        if shape.is_empty() {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "top_k needs at least one axis",
            ));
        }
        if desc.dtype != DType::Float32 && desc.dtype != DType::UInt32 {
            return Err(error(
                ErrorCode::UnsupportedDType,
                "top_k writes Float32 values or UInt32 positions",
            ));
        }
        let len = shape[shape.len() - 1];
        let k = desc.shape.last().copied().unwrap_or(1);
        if desc.shape[..desc.shape.len().saturating_sub(1)] != shape[..shape.len() - 1]
            || desc.shape.len() != shape.len()
        {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        if k > MAX_TOP_K {
            return Err(error(
                ErrorCode::UnsupportedRank,
                format!("top_k takes at most {MAX_TOP_K} elements"),
            ));
        }
        if k > len {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "top_k takes more elements than a line has",
            ));
        }
        let rows = stored_rows(rows, shared);
        let lines_per_row: usize = shape[..shape.len() - 1].iter().product();
        let total_lines = lines_per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        // The values and the positions have the same shape, of `k` on the last axis.
        let values_desc = TensorDescriptor::new(DType::Float32, desc.shape.clone());
        let positions_desc = TensorDescriptor::new(DType::UInt32, desc.shape.clone());
        let values = self.alloc_value(&values_desc, rows, shared)?;
        let positions = self.alloc_value(&positions_desc, rows, shared)?;
        if total_lines == 0 || k == 0 {
            return Ok((values, positions));
        }
        let in_row = input.row_elements();
        let total_u64 = total_lines as u64;
        let lines_u64 = lines_per_row as u64;
        let len_u64 = len as u64;
        let k_u64 = k as u64;
        if len <= 32 && k > 1 {
            // One warp per line, see `top_k_small`.
            let mut builder = self.stream.launch_builder(&self.top_k_small);
            builder
                .arg(&*input.buf)
                .arg(&*values.buf)
                .arg(&*positions.buf)
                .arg(&total_u64)
                .arg(&lines_u64)
                .arg(&in_row)
                .arg(&len_u64)
                .arg(&k_u64);
            let config = LaunchConfig {
                grid_dim: (
                    u32::try_from(total_lines)
                        .map_err(|_| error(ErrorCode::SizeOverflow, "too many lines for top_k"))?,
                    1,
                    1,
                ),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match the parameters of `top_k_small`, and the
            // launch has one warp per line, which the kernel checks again.
            unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
            return Ok((values, positions));
        }
        if k == 1 && len > 0 {
            // One block of 256 threads per line, see `top1_f32`.
            let mut builder = self.stream.launch_builder(&self.top1_f32);
            builder
                .arg(&*input.buf)
                .arg(&*values.buf)
                .arg(&*positions.buf)
                .arg(&total_u64)
                .arg(&lines_u64)
                .arg(&in_row)
                .arg(&len_u64);
            let config = LaunchConfig {
                grid_dim: (
                    u32::try_from(total_lines)
                        .map_err(|_| error(ErrorCode::SizeOverflow, "too many lines for top_k"))?,
                    1,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match the parameters of `top1_f32`, and the
            // launch has one block per line, which the kernel checks again.
            unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
            return Ok((values, positions));
        }
        let mut builder = self.stream.launch_builder(&self.top_k_f32);
        builder
            .arg(&*input.buf)
            .arg(&*values.buf)
            .arg(&*positions.buf)
            .arg(&total_u64)
            .arg(&lines_u64)
            .arg(&in_row)
            .arg(&len_u64)
            .arg(&k_u64);
        // One block per line. The threads of a block share the k best of the line.
        // Threads beyond the length of a line would only add to the serial merge.
        let base: u32 = if k <= 16 { 128 } else { 64 };
        let threads = base.min(u32::try_from(len).unwrap_or(u32::MAX)).max(1);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(total_lines)
                    .map_err(|_| error(ErrorCode::SizeOverflow, "too many lines for top_k"))?,
                1,
                1,
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: threads * (k as u32) * 8 + threads * 4,
        };
        // SAFETY: the arguments match the parameters of `top_k_f32`, and the
        // launch has one block per line, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok((values, positions))
    }
}
