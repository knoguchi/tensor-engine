//! An ordered scan for adaptive linear filters with a matrix-valued state.
use crate::{Device, GraphBuffer, error};
use objc2_metal::MTLComputePipelineState;
use tensor_engine_core::{ErrorCode, TensorError};

/// Dense row-major Float32 inputs on one queue. For T steps and B independent
/// streams, each with an R by C state, time varies slowest. The key and
/// query may refer to the same data.
pub struct RankOneScan<'a> {
    /// `[T, B, R, C]`. T, B and C must be positive and `1 <= R <= 128`.
    pub shape: [usize; 4],
    /// `[B, R, C]`
    pub initial: &'a GraphBuffer,
    /// `[T, B, R]`
    pub key: &'a GraphBuffer,
    /// `[T, B, C]`
    pub target: &'a GraphBuffer,
    /// `[T, B, R]`
    pub query: &'a GraphBuffer,
    /// `[T, B]`
    pub decay: &'a GraphBuffer,
    /// `[T, B]`
    pub gain: &'a GraphBuffer,
}

impl Device {
    /// Enqueue the ordered recurrence S = decay * S, then
    /// S += key × (gain * (target − keyᵀ S)), emitting queryᵀ S at each step.
    /// Returns the final state `[B, R, C]` and all projections `[T, B, C]`.
    /// Forward the state directly into another scan to continue a sequence.
    /// Reductions use a SIMD tree. Requires a 32-lane Metal pipeline.
    pub fn enqueue_rank_one_scan(
        &mut self,
        op: RankOneScan<'_>,
    ) -> Result<(GraphBuffer, GraphBuffer), TensorError> {
        let [t, b, r, c] = op.shape;
        if op.shape.contains(&0) || r > 128 {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "invalid rank-one scan shape",
            ));
        }
        if self.rank_one_scan.threadExecutionWidth() != 32 {
            return Err(error(
                ErrorCode::InvalidGraph,
                "scan requires 32 SIMD lanes",
            ));
        }
        // All flattened indices and loop counters in the shader are uint.
        let bytes = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| error(ErrorCode::SizeOverflow, "rank-one scan size overflow"))
        };
        let state_size = bytes(&[b, r, c])?;
        let vectors = bytes(&[t, b, r])?;
        let values = bytes(&[t, b, c])?;
        let factors = bytes(&[t, b])?;
        for (input, len) in [
            (op.initial, state_size),
            (op.key, vectors),
            (op.target, values),
            (op.query, vectors),
            (op.decay, factors),
            (op.gain, factors),
        ] {
            if input.len != len || !self.pool.same_queue(&input.pool) {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "invalid rank-one scan input",
                ));
            }
        }
        let state = self.graph_buffer(state_size)?;
        let output = self.graph_buffer(values)?;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.rank_one_scan,
                &[
                    &op.initial.buffer,
                    &op.key.buffer,
                    &op.target.buffer,
                    &op.query.buffer,
                    &op.decay.buffer,
                    &op.gain.buffer,
                    &state.buffer,
                    &output.buffer,
                ],
                &op.shape.map(|n| n as u32),
                [32, c, b],
            );
            Ok(())
        })?;
        Ok((state, output))
    }
}
