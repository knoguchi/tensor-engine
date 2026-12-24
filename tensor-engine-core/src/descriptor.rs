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

    /// Checks that the columns of the matrices consist of whole blocks, if
    /// the dtype has blocks.
    pub fn check_blocks(&self) -> Result<(), TensorError> {
        let (len, _) = self.dtype.block();
        if len == 1 {
            return Ok(());
        }
        match self.shape.as_slice() {
            [.., rows, _] if rows.is_multiple_of(len) => Ok(()),
            [.., rows, _] => Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                format!(
                    "{rows} rows of {:?} are not a multiple of {len}",
                    self.dtype
                ),
            )),
            shape => Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                format!("{:?} of rank {}", self.dtype, shape.len()),
            )),
        }
    }

    /// Size in bytes of `count` dense tensors of this type.
    pub fn byte_size(&self, count: usize) -> Result<usize, TensorError> {
        self.check_blocks()?;
        // Tested first so that the result does not depend on where the zero
        // appears among very large dimensions.
        if self.shape.contains(&0) {
            return Ok(0);
        }
        let (len, bytes) = self.dtype.block();
        self.shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
            .and_then(|elements| (elements / len).checked_mul(bytes))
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

    #[test]
    fn blocks_cover_whole_columns() {
        let size = |shape: &[usize]| {
            TensorDescriptor::new(DType::Q8_0, shape)
                .byte_size(2)
                .map_err(|e| e.code())
        };
        assert_eq!(size(&[64, 3]), Ok(2 * 2 * 3 * 34));
        assert_eq!(size(&[5, 32, 1]), Ok(2 * 5 * 34));
        assert_eq!(size(&[0, 3]), Ok(0));
        assert_eq!(size(&[3, 32]), Err(ErrorCode::ShapeMismatch));
        assert_eq!(size(&[32]), Err(ErrorCode::UnsupportedRank));
    }
}
