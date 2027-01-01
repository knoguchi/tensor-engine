//! Dense resident inputs shared by the GPU scan implementations.
use tensor_engine_core::{ErrorCode, TensorError};

/// Dense row-major Float32 inputs on one queue. For T steps and B independent
/// streams, each with an R by C state, time varies slowest. The key and
/// query may refer to the same data.
pub struct RankOneScan<'a, Buffer> {
    /// `[T, B, R, C]`. T, B and C must be positive and `1 <= R <= 128`.
    pub shape: [usize; 4],
    /// `[B, R, C]`
    pub initial: &'a Buffer,
    /// `[T, B, R]`
    pub key: &'a Buffer,
    /// `[T, B, C]`
    pub target: &'a Buffer,
    /// `[T, B, R]`
    pub query: &'a Buffer,
    /// `[T, B]`
    pub decay: &'a Buffer,
    /// `[T, B]`
    pub gain: &'a Buffer,
}

impl<'a, Buffer> RankOneScan<'a, Buffer> {
    /// Input order used by the resident graph execution interface.
    pub fn inputs(&self) -> [&'a Buffer; 6] {
        [
            self.initial,
            self.key,
            self.target,
            self.query,
            self.decay,
            self.gain,
        ]
    }

    /// Byte lengths in input order, with the final state and projections
    /// matching the initial state and target respectively.
    pub fn input_bytes(shape: [usize; 4]) -> Result<[usize; 6], TensorError> {
        let [t, b, r, c] = shape;
        if shape.contains(&0) || r > 128 {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "invalid rank-one scan shape",
            ));
        }
        // All flattened indices and loop counters in the shader are uint.
        let bytes = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| {
                    TensorError::new(ErrorCode::SizeOverflow, "rank-one scan size overflow")
                })
        };
        let state_size = bytes(&[b, r, c])?;
        let vectors = bytes(&[t, b, r])?;
        let values = bytes(&[t, b, c])?;
        let factors = bytes(&[t, b])?;
        let sizes = [state_size, vectors, values, vectors, factors, factors];
        Ok(sizes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_sizes_follow_time_major_operand_order() {
        assert_eq!(
            RankOneScan::<()>::input_bytes([3, 2, 5, 7]).unwrap(),
            [280, 120, 168, 120, 24, 24]
        );
        // The size fits in a 64-bit host word, but a GPU index would wrap.
        for shape in [[1, 65536, 1, 65536], [65536, 65536, 1, 1]] {
            assert_eq!(
                RankOneScan::<()>::input_bytes(shape).unwrap_err().code(),
                ErrorCode::SizeOverflow
            );
        }
    }
}
