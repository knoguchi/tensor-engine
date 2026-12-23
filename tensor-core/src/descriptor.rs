use crate::{DType, ErrorCode, TensorError};

/// Logical tensor type: dtype and shape, with no physical properties.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorDescriptor {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorDescriptor {
    pub fn new(dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            dtype,
            shape: shape.into(),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Size in bytes of `count` dense tensors of this type.
    pub fn byte_size(&self, count: usize) -> Result<usize, TensorError> {
        // Tested first so that the result does not depend on where the zero
        // appears among very large dimensions.
        if self.shape.contains(&0) {
            return Ok(0);
        }
        self.shape
            .iter()
            .try_fold(self.dtype.size(), |size, &dim| size.checked_mul(dim))
            .and_then(|size| size.checked_mul(count))
            .ok_or_else(|| {
                TensorError::new(
                    ErrorCode::SizeOverflow,
                    format!("{count} tensors of shape {:?} are too large", self.shape),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_size_covers_scalars_zeros_and_overflow() {
        let size = |shape: &[usize], count| {
            TensorDescriptor::new(DType::Float32, shape)
                .byte_size(count)
                .map_err(|e| e.code())
        };
        assert_eq!(size(&[], 1), Ok(4));
        assert_eq!(size(&[2, 3], 5), Ok(120));
        assert_eq!(size(&[2, 3], 0), Ok(0));
        assert_eq!(size(&[usize::MAX, usize::MAX, 0], 7), Ok(0));
        assert_eq!(size(&[usize::MAX], 1), Err(ErrorCode::SizeOverflow));
        assert_eq!(size(&[2], usize::MAX), Err(ErrorCode::SizeOverflow));
    }
}
