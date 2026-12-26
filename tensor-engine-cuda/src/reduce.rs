//! Sums along an axis, and softmax, on the device, as
//! `tensor_engine_cpu::ops::reduce_sum` and `softmax` compute them.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use tensor_engine_core::{
    DType, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};

use crate::dev::{DevValue, require_dtype, stored_rows};
use crate::{Device, driver_error, error, to_u32};

impl Device {
    /// Sums `input` along `axis` into `output`, which keeps that axis with
    /// size 1. Only `Float32` is supported.
    pub fn reduce_sum(
        &self,
        input: &TensorBatch<'_>,
        axis: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out = self.reduce_sum_dev(&value, axis, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// Softmax along the last axis of `input`, into `output` of the same
    /// shape. Only `Float32` is supported.
    pub fn softmax(
        &self,
        input: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = self.upload_batch(input)?;
        let out = self.softmax_dev(&value, &output.descriptor, output.rows, false)?;
        self.download_to(&out, output)
    }

    /// RMS normalization along the last axis of `input`, times `weight` of shape
    /// `[last]`, for `rows` rows of `desc`.
    pub(crate) fn rms_norm_dev(
        &self,
        input: &DevValue,
        weight: &DevValue,
        epsilon: f64,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "rms_norm")?;
        let shape = &input.desc.shape;
        let len = shape.last().copied().unwrap_or(0);
        if len == 0 || desc.shape != *shape || weight.desc.shape != [len] || shared {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "rms_norm needs a line of values and a weight of its size",
            ));
        }
        let rows = stored_rows(rows, shared);
        let per_row: usize = shape.iter().product();
        let out = self.alloc_value(desc, rows, shared)?;
        if per_row == 0 || rows == 0 {
            return Ok(out);
        }
        let lines_per_row = per_row / len;
        let total_lines = lines_per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let in_row = input.row_elements();
        let (total_u64, lines_u64, len_u64) =
            (total_lines as u64, lines_per_row as u64, len as u64);
        let epsilon = epsilon as f32;
        let mut builder = self.stream.launch_builder(&self.rms_norm_f32);
        builder
            .arg(&*input.buf)
            .arg(&*weight.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&lines_u64)
            .arg(&in_row)
            .arg(&len_u64)
            .arg(&epsilon);
        // One block of 256 threads per line, see `rms_norm_f32`.
        let config = LaunchConfig {
            grid_dim: (to_u32(total_lines)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `rms_norm_f32`, and the
        // grid has one block per line, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `silu(gate) * up` on device values of one shape, per row, for `rows` rows of `desc`.
    pub(crate) fn silu_mul_dev(
        &self,
        gate: &DevValue,
        up: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "silu_mul")?;
        if gate.desc.shape != desc.shape
            || up.desc.shape != desc.shape
            || gate.shared
            || up.shared
            || shared
        {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "silu_mul needs per-row operands of the output's shape",
            ));
        }
        let rows = stored_rows(rows, shared);
        let per_row: usize = desc.shape.iter().product();
        let total = per_row * rows;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let total_u64 = total as u64;
        let mut builder = self.stream.launch_builder(&self.silu_mul_f32);
        builder
            .arg(&*gate.buf)
            .arg(&*up.buf)
            .arg(&*out.buf)
            .arg(&total_u64);
        let config = LaunchConfig {
            grid_dim: (to_u32(total.div_ceil(256))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `silu_mul_f32`, and the
        // grid covers every element, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// Rotary embedding of `input` (`[..., tokens, head]`) with `cos` and `sin` of
    /// shape `[tokens, head / 2, 1]`, shared by the rows, into `desc`.
    pub(crate) fn rope_dev(
        &self,
        input: &DevValue,
        cos: &DevValue,
        sin: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "rope")?;
        let shape = &input.desc.shape;
        let rank = shape.len();
        if rank < 2 || desc.shape != *shape || input.shared || shared {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "rope needs per-row values of the output's shape",
            ));
        }
        let (tokens, head) = (shape[rank - 2], shape[rank - 1]);
        if head == 0 || head % 2 != 0 || !cos.shared || !sin.shared {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "rope needs pairs and shared angles",
            ));
        }
        let half = head / 2;
        let rows = stored_rows(rows, shared);
        let per_row: usize = shape.iter().product();
        let out = self.alloc_value(desc, rows, shared)?;
        let total_pairs = (per_row / 2) * rows;
        if total_pairs == 0 {
            return Ok(out);
        }
        let (total_u64, tokens_u64, half_u64) = (total_pairs as u64, tokens as u64, half as u64);
        let mut builder = self.stream.launch_builder(&self.rope_f32);
        builder
            .arg(&*input.buf)
            .arg(&*cos.buf)
            .arg(&*sin.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&tokens_u64)
            .arg(&half_u64);
        let config = LaunchConfig {
            grid_dim: (to_u32(total_pairs.div_ceil(256))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `rope_f32`, and the grid
        // covers every pair, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// Attention over blocks (see `Node::Attention`) for `rows` rows of `desc`.
    /// At most eight blocks, and at most 12288 positions.
    pub(crate) fn attention_dev(
        &self,
        query: &DevValue,
        mask: &DevValue,
        blocks: &[(&DevValue, &DevValue)],
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "attention")?;
        let shape = &query.desc.shape;
        if shape.len() != 4 || desc.shape != *shape || query.shared || shared {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "attention needs a query of rank 4",
            ));
        }
        if blocks.is_empty() || blocks.len() > 8 {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "attention takes one to eight blocks",
            ));
        }
        let (kv_heads, groups, tokens, head) = (shape[0], shape[1], shape[2], shape[3]);
        let mut lens = [0u64; 8];
        let mut positions = 0usize;
        for (i, (keys, values)) in blocks.iter().enumerate() {
            let len = keys.desc.shape.get(1).copied().unwrap_or(0);
            if keys.desc.shape != [kv_heads, len, head] || values.desc.shape != keys.desc.shape {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "attention needs blocks of [kv_heads, len, head]",
                ));
            }
            lens[i] = len as u64;
            positions += len;
        }
        if positions == 0 || positions > 12288 {
            return Err(error(
                ErrorCode::UnsupportedRank,
                "attention takes 1 to 12288 positions",
            ));
        }
        let rows = stored_rows(rows, shared);
        let out = self.alloc_value(desc, rows, shared)?;
        let lines_per_row = kv_heads * groups * tokens;
        let total_lines = lines_per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        if total_lines == 0 || head == 0 {
            return Ok(out);
        }
        let mask_row = if mask.shared { 0 } else { mask.row_elements() };
        let mut keys: Vec<&cudarc::driver::CudaSlice<u8>> =
            blocks.iter().map(|(k, _)| &*k.buf).collect();
        let mut values: Vec<&cudarc::driver::CudaSlice<u8>> =
            blocks.iter().map(|(_, v)| &*v.buf).collect();
        while keys.len() < 8 {
            keys.push(keys[0]);
            values.push(values[0]);
        }
        let u = |x: usize| x as u64;
        let (blocks_u, kv_u, groups_u, tokens_u, head_u) =
            (u(blocks.len()), u(kv_heads), u(groups), u(tokens), u(head));
        let (positions_u, lines_u, total_u) = (u(positions), u(lines_per_row), u(total_lines));
        let mut builder = self.stream.launch_builder(&self.attention_f32);
        builder.arg(&*query.buf).arg(&*mask.buf).arg(&*out.buf);
        for k in &keys {
            builder.arg(*k);
        }
        for v in &values {
            builder.arg(*v);
        }
        builder
            .arg(&lens)
            .arg(&blocks_u)
            .arg(&kv_u)
            .arg(&groups_u)
            .arg(&tokens_u)
            .arg(&head_u)
            .arg(&positions_u)
            .arg(&mask_row)
            .arg(&lines_u)
            .arg(&total_u);
        let config = LaunchConfig {
            grid_dim: (to_u32(total_lines)?, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: (positions * 4) as u32,
        };
        // SAFETY: the arguments match the parameters of `attention_f32`, and the
        // grid has one block per line, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `reduce_sum` on device values, for `rows` rows of `desc`.
    pub(crate) fn reduce_sum_dev(
        &self,
        input: &DevValue,
        axis: usize,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "reduce_sum")?;
        let shape = &input.desc.shape;
        if axis >= shape.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "reduce axis is out of range",
            ));
        }
        let mut expected = shape.clone();
        expected[axis] = 1;
        if desc.shape != expected {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        let rows = stored_rows(rows, shared);
        let len: usize = shape[axis];
        let inner: usize = shape[axis + 1..].iter().product();
        let out_per_row: usize = expected.iter().product();
        let total = out_per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let out = self.alloc_value(desc, rows, shared)?;
        if total == 0 {
            return Ok(out);
        }
        let in_row = input.row_elements();
        let total_u64 = total as u64;
        let out_per_row_u64 = out_per_row as u64;
        let len_u64 = len as u64;
        let inner_u64 = inner as u64;
        let mut builder = self.stream.launch_builder(&self.reduce_sum_f32);
        builder
            .arg(&*input.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&out_per_row_u64)
            .arg(&in_row)
            .arg(&len_u64)
            .arg(&inner_u64);
        // One block of 256 threads per output element, see `reduce_sum_f32`.
        let config = LaunchConfig {
            grid_dim: (to_u32(total)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `reduce_sum_f32`, and
        // the grid has one block per output element, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// `softmax` on device values, for `rows` rows of `desc`.
    pub(crate) fn softmax_dev(
        &self,
        input: &DevValue,
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "softmax")?;
        let shape = &input.desc.shape;
        if desc.shape != *shape {
            return Err(error(
                ErrorCode::OutputMismatch,
                "output has the wrong shape",
            ));
        }
        let rows = stored_rows(rows, shared);
        let len: usize = shape.last().copied().unwrap_or(1);
        let per_row: usize = shape.iter().product();
        let out = self.alloc_value(desc, rows, shared)?;
        if len == 0 || per_row == 0 || rows == 0 {
            return Ok(out);
        }
        let lines_per_row = per_row / len;
        let total_lines = lines_per_row
            .checked_mul(rows)
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "output is too large"))?;
        let in_row = input.row_elements();
        let total_u64 = total_lines as u64;
        let lines_u64 = lines_per_row as u64;
        let len_u64 = len as u64;
        let mut builder = self.stream.launch_builder(&self.softmax_f32);
        builder
            .arg(&*input.buf)
            .arg(&*out.buf)
            .arg(&total_u64)
            .arg(&lines_u64)
            .arg(&in_row)
            .arg(&len_u64);
        // One block of 256 threads per line, see `softmax_f32`.
        let config = LaunchConfig {
            grid_dim: (to_u32(total_lines)?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `softmax_f32`, and the
        // grid has one block per line, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }

    /// Softmax-weighted sums over blocks of rows, into `output` of shape `[c]`.
    ///
    /// Block `i` has the scores `scores[i]` of shape `[n_i]` and the values
    /// `values[i]` of shape `[n_i, c]`. The result is the sum over all blocks of
    /// `softmax(scores) * values`, as if the blocks were one. Each block is
    /// reduced on its own and the results are combined with log-sum-exp, so the
    /// order of the blocks does not change the result. A block has at most
    /// 12288 scores, which fit in shared memory. Only `Float32` is supported.
    pub fn softmax_weighted_sum(
        &self,
        scores: &[TensorBatch<'_>],
        values: &[TensorBatch<'_>],
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        if output.rows != 1 || scores.is_empty() || scores.len() != values.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "softmax_weighted_sum needs one output row and one value batch per score batch",
            ));
        }
        let mut score_dev = Vec::with_capacity(scores.len());
        let mut value_dev = Vec::with_capacity(values.len());
        for (s, v) in scores.iter().zip(values) {
            check_block(s, v, &output.descriptor.shape)?;
            score_dev.push(self.upload_batch(s)?);
            value_dev.push(self.upload_batch(v)?);
        }
        let score_refs: Vec<&DevValue> = score_dev.iter().collect();
        let value_refs: Vec<&DevValue> = value_dev.iter().collect();
        let out =
            self.softmax_weighted_sum_dev(&score_refs, &value_refs, &output.descriptor, 1, false)?;
        self.download_to(&out, output)
    }

    /// `softmax_weighted_sum` on device values, for `rows` rows of `desc`, which
    /// has the shape `[c]`. A shared input has one stored row and is read by
    /// every row.
    pub(crate) fn softmax_weighted_sum_dev(
        &self,
        scores: &[&DevValue],
        values: &[&DevValue],
        desc: &TensorDescriptor,
        rows: usize,
        shared: bool,
    ) -> Result<DevValue, TensorError> {
        require_dtype(desc, &[DType::Float32], "softmax_weighted_sum")?;
        let c = match desc.shape.as_slice() {
            [c] => *c,
            _ => {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "softmax_weighted_sum writes rows of shape [c]",
                ));
            }
        };
        let parts = scores.len();
        if parts == 0 || parts != values.len() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "softmax_weighted_sum needs one value batch per score batch",
            ));
        }
        let mut sizes = Vec::with_capacity(parts);
        for (s, v) in scores.iter().zip(values) {
            let n: usize = s.desc.shape.iter().product();
            if s.desc.shape.len() != 1 || n == 0 || n > MAX_SCORES || v.desc.shape != [n, c] {
                return Err(error(
                    ErrorCode::ShapeMismatch,
                    "a block needs scores [n] and values [n, c], with n from 1 to 12288",
                ));
            }
            sizes.push(n);
        }
        let stored = stored_rows(rows, shared);
        let out = self.alloc_value(desc, rows, shared)?;
        if stored == 0 {
            return Ok(out);
        }
        let stat = |shape: &[usize]| {
            self.alloc_value(&TensorDescriptor::new(DType::Float32, shape), 1, false)
        };
        let m = stat(&[stored * parts])?;
        let l = stat(&[stored * parts])?;
        let o = stat(&[stored * parts, c])?;
        let c_u32 = to_u32(c)?;
        for (part, (&n, (s, v))) in sizes.iter().zip(scores.iter().zip(values)).enumerate() {
            let (part, parts_u32, n_u32) = (to_u32(part)?, to_u32(parts)?, to_u32(n)?);
            let score_row = s.row_elements();
            let value_row = v.row_elements();
            let mut builder = self.stream.launch_builder(&self.softmax_partial_f32);
            builder
                .arg(&*s.buf)
                .arg(&*v.buf)
                .arg(&*m.buf)
                .arg(&*l.buf)
                .arg(&*o.buf)
                .arg(&part)
                .arg(&parts_u32)
                .arg(&n_u32)
                .arg(&c_u32)
                .arg(&score_row)
                .arg(&value_row);
            // One grid row per stored row, and one block of 256 threads; the n exponentials are in shared memory.
            let config = LaunchConfig {
                grid_dim: (to_u32(stored)?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (n * 4) as u32,
            };
            // SAFETY: the arguments match the parameters of `softmax_partial_f32`; the
            // shared memory holds the `n` exponentials, and each row's slot `part` exists.
            unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        }
        let parts_u32 = to_u32(parts)?;
        let mut builder = self.stream.launch_builder(&self.softmax_merge_f32);
        builder
            .arg(&*m.buf)
            .arg(&*l.buf)
            .arg(&*o.buf)
            .arg(&*out.buf)
            .arg(&parts_u32)
            .arg(&c_u32);
        let config = LaunchConfig {
            grid_dim: (to_u32(c.div_ceil(256).max(1))?, to_u32(stored)?, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the arguments match the parameters of `softmax_merge_f32`; the grid
        // covers the `c` columns and the stored rows, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(out)
    }
}

/// Largest block of `softmax_weighted_sum`: its scores fit in shared memory.
const MAX_SCORES: usize = 48 * 1024 / 4;

/// Checks one block of host inputs against the output shape `[c]`.
fn check_block(
    scores: &TensorBatch<'_>,
    values: &TensorBatch<'_>,
    output_shape: &[usize],
) -> Result<(), TensorError> {
    let (n, c) = match (scores.descriptor.shape.as_slice(), output_shape) {
        ([n], [c]) => (*n, *c),
        _ => {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "scores of a block have shape [n], and the output [c]",
            ));
        }
    };
    if n == 0
        || n > MAX_SCORES
        || scores.descriptor.dtype != DType::Float32
        || scores.rows != 1
        || scores.is_constant
        || values.descriptor.dtype != DType::Float32
        || values.descriptor.shape != [n, c]
        || values.rows != 1
        || values.is_constant
    {
        return Err(error(
            ErrorCode::ShapeMismatch,
            "a block needs float32 scores [n] and values [n, c], one row each, with n from 1 to 12288",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tensor_engine_core::{BufferView, MutableBufferView};

    use super::*;

    fn pattern(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104729) % 2001) as f32 - 1000.0) / 1000.0)
            .collect()
    }

    fn batch(shape: &[usize], data: &[f32]) -> TensorBatch<'static> {
        // The data is leaked for the test: a batch borrows its buffer.
        let data: &'static [f32] = Box::leak(data.to_vec().into_boxed_slice());
        TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            data: BufferView::from_slice(data),
            rows: 1,
            is_constant: false,
        }
    }

    #[test]
    #[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
    fn softmax_weighted_sum_over_blocks_matches_the_reference_in_any_order() {
        const C: usize = 5;
        let sizes = [1024usize, 1024, 452];
        let total: usize = sizes.iter().sum();
        let scores = pattern(total, 1);
        let values = pattern(total * C, 2);
        let device = Device::with_ordinal(0).unwrap();

        // Reference in f64 over all rows at once.
        let big = scores.iter().map(|&s| s as f64).fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|&s| (s as f64 - big).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let expected: Vec<f32> = (0..C)
            .map(|j| {
                (0..total)
                    .map(|i| weights[i] * values[i * C + j] as f64)
                    .sum::<f64>() as f32
                    / sum as f32
            })
            .collect();

        let mut score_batches = Vec::new();
        let mut value_batches = Vec::new();
        let mut at = 0;
        for &n in &sizes {
            score_batches.push(batch(&[n], &scores[at..at + n]));
            value_batches.push(batch(&[n, C], &values[at * C..(at + n) * C]));
            at += n;
        }
        let run = |scores: &[TensorBatch<'_>], values: &[TensorBatch<'_>]| {
            let mut out = vec![0f32; C];
            let mut output = TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [C]),
                data: MutableBufferView::from_slice(&mut out),
                rows: 1,
            };
            device
                .softmax_weighted_sum(scores, values, &mut output)
                .unwrap();
            out
        };
        for (g, e) in run(&score_batches, &value_batches).iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
        let rev_scores: Vec<_> = score_batches.into_iter().rev().collect();
        let rev_values: Vec<_> = value_batches.into_iter().rev().collect();
        for (g, e) in run(&rev_scores, &rev_values).iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
    }
}
