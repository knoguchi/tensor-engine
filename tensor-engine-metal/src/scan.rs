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
        self.encode_rank_one_scan(
            op.shape,
            [op.initial, op.key, op.target, op.query, op.decay, op.gain],
            None,
        )
    }

    pub(super) fn scan_supported(&self) -> bool {
        self.rank_one_scan.threadExecutionWidth() == 32
    }

    // Explicit calls require whole tensors. Graph operands can also be
    // dense subranges, with offsets relative to the current resident view.
    pub(super) fn encode_rank_one_scan(
        &mut self,
        shape: [usize; 4],
        inputs: [&GraphBuffer; 6],
        offsets: Option<[usize; 6]>,
    ) -> Result<(GraphBuffer, GraphBuffer), TensorError> {
        let [t, b, r, c] = shape;
        if shape.contains(&0) || r > 128 {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "invalid rank-one scan shape",
            ));
        }
        if !self.scan_supported() {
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
        let sizes = [state_size, vectors, values, vectors, factors, factors];
        let whole = offsets.is_none();
        let offsets = offsets.unwrap_or_default();
        for ((input, len), offset) in inputs.into_iter().zip(sizes).zip(offsets) {
            if !self.pool.same_queue(&input.pool)
                || (whole && input.len != len)
                || !offset.is_multiple_of(size_of::<f32>())
                || offset.checked_add(len).is_none_or(|end| end > input.len)
            {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "invalid rank-one scan input",
                ));
            }
        }
        // The validated ranges fit within each view's backing allocation.
        // Retain only bindings that need a different Metal byte offset.
        let views = std::array::from_fn::<_, 6, _>(|i| {
            (offsets[i] != 0).then(|| {
                let mut binding = inputs[i].buffer.clone();
                binding.offset += offsets[i];
                binding
            })
        });
        let [initial, key, target, query, decay, gain] =
            std::array::from_fn(|i| views[i].as_ref().unwrap_or(&inputs[i].buffer));
        let state = self.graph_buffer(state_size)?;
        let output = self.graph_buffer(values)?;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.rank_one_scan,
                &[
                    initial,
                    key,
                    target,
                    query,
                    decay,
                    gain,
                    &state.buffer,
                    &output.buffer,
                ],
                &shape.map(|n| n as u32),
                [32, c, b],
            );
            Ok(())
        })?;
        if crate::timeline::start().is_some() {
            eprintln!("rank_one_scan,{t},{b},{r},{c}");
        }
        Ok((state, output))
    }
}
