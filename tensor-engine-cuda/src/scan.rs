//! Ordered matrix updates for adaptive linear filters.
use super::{Device, GraphBuffer, driver_error, error};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use tensor_engine_core::{ErrorCode, TensorError};

/// Dense resident Float32 buffers for an ordered matrix recurrence.
pub type RankOneScan<'a> = tensor_engine_runtime::RankOneScan<'a, GraphBuffer>;

impl Device {
    /// Enqueue S = decay * S followed by
    /// S += key × (gain * (target − keyᵀ S)), emitting queryᵀ S at every step.
    /// Supply complete Float32 tensors on this stream. The returned final
    /// state `[B, R, C]` can feed the next scan directly. Projections have
    /// shape `[T, B, C]` in time order. No host synchronization is performed.
    pub fn enqueue_rank_one_scan(
        &mut self,
        op: RankOneScan<'_>,
    ) -> Result<(GraphBuffer, GraphBuffer), TensorError> {
        self.encode_rank_one_scan(op.shape, &op.inputs(), None)
    }

    // Only graph recognition can bind a subrange within a larger operand.
    pub(super) fn encode_rank_one_scan(
        &mut self,
        shape: [usize; 4],
        inputs: &[&GraphBuffer],
        offsets: Option<[usize; 6]>,
    ) -> Result<(GraphBuffer, GraphBuffer), TensorError> {
        let [_, b, _, c] = shape;
        if self.recording.is_some()
            || inputs.len() != 6
            || (offsets.is_some() && (shape.contains(&0) || shape[2] > 128))
        {
            return Err(error(ErrorCode::InvalidGraph, "invalid rank-one scan"));
        }
        let sizes = RankOneScan::input_bytes(shape)?;
        let [state_size, _, values, ..] = sizes;
        let whole = offsets.is_none();
        let offsets = offsets.unwrap_or_default();
        for ((input, len), offset) in inputs.iter().zip(sizes).zip(offsets) {
            if !input.is_on(self)
                || (whole && input.byte_len() != len)
                || !offset.is_multiple_of(4)
                || offset
                    .checked_add(len)
                    .is_none_or(|end| end > input.byte_len())
            {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "invalid rank-one scan input",
                ));
            }
        }
        let mut state = self.resident_buffer(state_size)?;
        let mut output = self.resident_buffer(values)?;
        let dims = shape.map(|n| n as u32);
        let starts = offsets.map(|n| (n / 4) as u64);
        let mut launch = self.stream.launch_builder(&self.scan_f32);
        for input in inputs {
            launch.arg(input.values());
        }
        launch.arg(state.values_mut()).arg(output.values_mut());
        for d in &dims {
            launch.arg(d);
        }
        for start in &starts {
            launch.arg(start);
        }
        // Full CUDA tiles use eight adjacent columns per block. Each batch
        // starts at a tile boundary, including on grid-stride iterations.
        let warps = if cfg!(not(te_rocm)) && shape[2] == 128 && c.is_multiple_of(8) {
            8
        } else {
            4
        };
        // SAFETY: checked contiguous ranges and uint indexing above. Each
        // warp writes one disjoint column, including every projected step.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (((b * c).div_ceil(warps).min(65535)) as u32, 1, 1),
                block_dim: (32 * warps as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("rank-one scan", &e))?;
        self.graph_kernel = Some("rank_one_scan_f32");
        Ok((state, output))
    }
}
