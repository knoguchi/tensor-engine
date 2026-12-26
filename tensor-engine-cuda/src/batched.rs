//! Matrix products with broadcast batch dimensions on the device, as
//! `tensor_engine_cpu::ops::matmul_nd` computes them. The left operand is
//! `Float32`; the right one is `Float32`, `Int8` or `Q8_0`. For the 8-bit
//! right operands, the left rows are rounded to 8 bits in groups of 32 values.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, Q8_BLOCK_BYTES, U64x8, require_dtype, stored_rows};
use crate::elementwise::broadcast_strides;
use crate::unary::launch_config;
use crate::{Device, driver_error, error, to_u32};

/// Quantized rows of the left operand, and the scale of each group.
type QuantizedRows = (Arc<CudaSlice<i8>>, Arc<CudaSlice<f32>>);

/// Most dimensions of the batch that the kernels take.
const MAX_BATCH_RANK: usize = 8;
const GROUP: usize = 32;

impl Device {
    /// Multiplies `lhs` by `rhs` matrix by matrix, for each position of the
    /// broadcast batch dimensions. If `selection` is given, `rhs` has rank 3
    /// and the right operand is `gather(rhs, selection, 0)`.
    pub fn matmul_nd(
        &self,
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        selection: Option<&TensorBatch<'_>>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let a = self.upload_batch(lhs)?;
        let b = self.upload_batch(rhs)?;
        let sel = selection
            .map(|indices| self.upload_batch(indices))
            .transpose()?;
        let fault = self.new_fault()?;
        let out = self.matmul_nd_dev(
            &a,
            &b,
            sel.as_ref(),
            &output.descriptor,
            output.rows,
            false,
            &fault,
        )?;
        self.check_fault(&fault, "matmul_nd")?;
        self.download_to(&out, output)
    }

    /// `matmul_nd` on device values, for `rows` rows of `desc`. A selected
    /// index past the matrices sets `fault`, which the caller checks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_nd_dev(
        &self,
        lhs: &DevValue,
        rhs: &DevValue,
        selection: Option<&DevValue>,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
        fault: &CudaSlice<u32>,
    ) -> Result<DevValue, TensorError> {
        require_dtype(&lhs.desc, &[DType::Float32], "matmul_nd left operand")?;
        require_dtype(desc, &[DType::Float32], "matmul_nd output")?;
        if !matches!(rhs.desc.dtype, DType::Float32 | DType::Int8 | DType::Q8_0) {
            return Err(error(
                ErrorCode::UnsupportedDType,
                format!(
                    "matmul_nd does not support {:?} on the right",
                    rhs.desc.dtype
                ),
            ));
        }
        let out_shape = &desc.shape;
        let out_rank = out_shape.len();
        let l_shape = &lhs.desc.shape;
        let r_shape = &rhs.desc.shape;
        if out_rank < 2 || l_shape.len() < 2 || r_shape.len() < 2 {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "matmul_nd needs operands of rank 2 or more",
            ));
        }
        let batch_rank = out_rank - 2;
        if batch_rank > MAX_BATCH_RANK {
            return Err(error(
                ErrorCode::UnsupportedRank,
                format!("matmul_nd takes at most {MAX_BATCH_RANK} batch dimensions"),
            ));
        }
        let (lhs_batch, lhs_matrix) = l_shape.split_at(l_shape.len() - 2);
        let (rhs_batch, rhs_matrix) = r_shape.split_at(r_shape.len() - 2);
        // The batch of a selection is the shape of its indices.
        let (rhs_batch, sel_bound): (&[usize], u64) = match selection {
            Some(indices) => {
                if r_shape.len() != 3 {
                    return Err(error(
                        ErrorCode::UnsupportedRank,
                        "a selection needs a right operand of rank 3",
                    ));
                }
                if indices.desc.dtype != DType::UInt32 {
                    return Err(error(
                        ErrorCode::DTypeMismatch,
                        "the selection needs UInt32 indices",
                    ));
                }
                (&indices.desc.shape, r_shape[0] as u64)
            }
            None => (rhs_batch, 0),
        };
        let (out_batch, out_result) = out_shape.split_at(batch_rank);
        let (r0, n, m) = (out_result[0], rhs_matrix[0], rhs_matrix[1]);
        if lhs_matrix != [r0, n] || out_result != [r0, m] {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "matrix shapes do not match",
            ));
        }
        let rows = stored_rows(rows, shared);
        let result_len = r0 * m;
        let batch_count: usize = out_batch.iter().product();
        let per_row_out = batch_count
            .checked_mul(result_len)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let total = self.total(per_row_out, rows)?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }

        let a_bs = broadcast_strides(lhs_batch, out_batch)?;
        let b_bs = broadcast_strides(rhs_batch, out_batch)?;
        let sel_row = selection.map_or(0, |indices| indices.row_elements());
        let has_sel = u32::from(selection.is_some());
        // Without a selection the kernels do not read this pointer.
        let sel_buffer = match selection {
            Some(indices) => indices.buf.clone(),
            None => lhs.buf.clone(),
        };
        let bdims = U64x8::from_usize(out_batch)?;
        let a_bs = U64x8::from_u64(&a_bs)?;
        let b_bs = U64x8::from_u64(&b_bs)?;

        let total_u64 = total as u64;
        let per_row_out_u64 = per_row_out as u64;
        let result_len_u64 = result_len as u64;
        let m_u64 = m as u64;
        let n_u64 = n as u64;
        let brank = batch_rank as u32;
        let r0_u64 = r0 as u64;
        let a_row = lhs.row_elements();
        let b_row = rhs.row_elements();
        let lhs_len = (r0 * n) as u64;

        match rhs.desc.dtype {
            DType::Float32 => {
                let rhs_len = (n * m) as u64;
                let mut builder = self.stream.launch_builder(&self.matmul_nd_f32);
                builder
                    .arg(&*lhs.buf)
                    .arg(&*rhs.buf)
                    .arg(&*sel_buffer)
                    .arg(&has_sel)
                    .arg(&sel_bound)
                    .arg(fault)
                    .arg(&*out.buf)
                    .arg(&total_u64)
                    .arg(&per_row_out_u64)
                    .arg(&result_len_u64)
                    .arg(&m_u64)
                    .arg(&n_u64)
                    .arg(&lhs_len)
                    .arg(&rhs_len)
                    .arg(&a_row)
                    .arg(&b_row)
                    .arg(&sel_row)
                    .arg(&brank)
                    .arg(&bdims)
                    .arg(&a_bs)
                    .arg(&b_bs);
                let config = LaunchConfig {
                    grid_dim: (to_u32(total)?, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: the arguments match the parameters of `matmul_nd_f32`, and
                // the grid covers every output element, which the kernel checks again.
                // One warp per output, see `matmul_nd_f32`.
                unsafe { builder.launch(config) }
                    .map_err(|e| driver_error("launch the kernel", &e))?;
            }
            DType::Int8 | DType::Q8_0 => {
                if rhs.desc.dtype == DType::Q8_0 && n % GROUP != 0 {
                    return Err(error(
                        ErrorCode::ShapeMismatch,
                        "Q8_0 matrices need rows of 32 values",
                    ));
                }
                let blocks = n.div_ceil(GROUP);
                let lhs_rows = lhs.rows * (l_shape.iter().product::<usize>() / n);
                let (q, scales) = self.quantize_rows(lhs, lhs_rows, n, blocks)?;
                // Quantized rows of one row of the left operand, 0 when it is shared.
                let a_rows = if lhs.shared {
                    0
                } else {
                    (l_shape.iter().product::<usize>() / n) as u64
                };
                let mat_bytes = if rhs.desc.dtype == DType::Int8 {
                    n * m
                } else {
                    m * blocks * Q8_BLOCK_BYTES
                };
                let wkind: u32 = u32::from(rhs.desc.dtype == DType::Q8_0);
                let b_bytes = if rhs.shared {
                    0
                } else {
                    (mat_bytes * rhs_batch_count(r_shape)) as u64
                };
                let mat_bytes = mat_bytes as u64;
                let blocks_u64 = blocks as u64;
                let mut builder = self.stream.launch_builder(&self.matmul_nd_quant);
                builder
                    .arg(&*q)
                    .arg(&*scales)
                    .arg(&*rhs.buf)
                    .arg(&*sel_buffer)
                    .arg(&has_sel)
                    .arg(&sel_bound)
                    .arg(fault)
                    .arg(&wkind)
                    .arg(&*out.buf)
                    .arg(&total_u64)
                    .arg(&per_row_out_u64)
                    .arg(&result_len_u64)
                    .arg(&m_u64)
                    .arg(&n_u64)
                    .arg(&blocks_u64)
                    .arg(&r0_u64)
                    .arg(&a_rows)
                    .arg(&b_bytes)
                    .arg(&mat_bytes)
                    .arg(&sel_row)
                    .arg(&brank)
                    .arg(&bdims)
                    .arg(&a_bs)
                    .arg(&b_bs);
                // Four warps per block, one output per warp, see `matmul_nd_quant`.
                let config = LaunchConfig {
                    grid_dim: (to_u32(total.div_ceil(4))?, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: the arguments match the parameters of `matmul_nd_quant`, and
                // the grid covers every output, which the kernel checks again.
                unsafe { builder.launch(config) }
                    .map_err(|e| driver_error("launch the kernel", &e))?;
            }
            _ => unreachable!("checked above"),
        }
        Ok(out)
    }

    /// Rounds the `rows` rows of `lhs`, of `n` values each, to 8 bits in groups
    /// of 32, as `quantize` does. Returns the values and the scale of each group.
    fn quantize_rows(
        &self,
        lhs: &DevValue,
        rows: usize,
        n: usize,
        blocks: usize,
    ) -> Result<QuantizedRows, TensorError> {
        // SAFETY: `quantize_group` (or `quantize`) writes every value and every
        // scale below before anything reads them.
        let q = unsafe { self.stream.alloc::<i8>((rows * n).max(1)) }
            .map_err(|e| driver_error("allocate the quantized rows", &e))?;
        // SAFETY: `quantize_group` (or `quantize`) writes every scale below
        // before anything reads them.
        let scales = unsafe { self.stream.alloc::<f32>((rows * blocks).max(1)) }
            .map_err(|e| driver_error("allocate the scales", &e))?;
        let total = rows * blocks;
        let (q, scales) = (Arc::new(q), Arc::new(scales));
        if total == 0 {
            return Ok((q, scales));
        }
        let rows_u32 = to_u32(rows)?;
        let n_u32 = to_u32(n)?;
        let blocks_u32 = to_u32(blocks)?;
        if n % GROUP == 0 {
            // One warp per group, see `quantize_group`.
            let mut builder = self.stream.launch_builder(&self.quantize_group);
            builder
                .arg(&*lhs.buf)
                .arg(&*q)
                .arg(&*scales)
                .arg(&rows_u32)
                .arg(&n_u32)
                .arg(&blocks_u32);
            let config = LaunchConfig {
                grid_dim: (to_u32(total)?, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the arguments match the parameters of `quantize_group`, and
            // the grid has one warp per group, which the kernel checks again.
            unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
            return Ok((q, scales));
        }
        let mut builder = self.stream.launch_builder(&self.quantize);
        builder
            .arg(&*lhs.buf)
            .arg(&*q)
            .arg(&*scales)
            .arg(&rows_u32)
            .arg(&n_u32)
            .arg(&blocks_u32);
        // SAFETY: the arguments match the parameters of `quantize`, and the grid
        // covers every group, which the kernel checks again.
        unsafe { builder.launch(launch_config(total)?) }
            .map_err(|e| driver_error("launch the kernel", &e))?;
        Ok((q, scales))
    }
}

fn rhs_batch_count(shape: &[usize]) -> usize {
    shape[..shape.len() - 2].iter().product()
}
