use crate::{ErrorCode, TensorError};

/// Two-dimensional cross-correlation with zero padding and OIHW filters.
/// Spatial pairs use height, width order. Padding is top, bottom, left, right.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Conv2d {
    pub padding: [usize; 4],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2d {
    fn default() -> Self {
        Self {
            padding: [0; 4],
            stride: [1; 2],
            dilation: [1; 2],
            groups: 1,
        }
    }
}

fn overflow() -> TensorError {
    TensorError::new(ErrorCode::SizeOverflow, "conv2d spatial extent overflow")
}

impl Conv2d {
    pub fn validate(&self) -> Result<(), TensorError> {
        if self.groups == 0 || self.stride.contains(&0) || self.dilation.contains(&0) {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "conv2d requires positive strides, dilations and groups",
            ));
        }
        Ok(())
    }

    /// Number of whole filter placements on one spatial axis.
    pub fn spatial_extent(
        &self,
        axis: usize,
        input: usize,
        kernel: usize,
    ) -> Result<usize, TensorError> {
        self.validate()?;
        if axis >= 2 || input == 0 || kernel == 0 {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "invalid conv2d spatial axis or size",
            ));
        }
        let padded = input
            .checked_add(self.padding[2 * axis])
            .and_then(|n| n.checked_add(self.padding[2 * axis + 1]))
            .ok_or_else(overflow)?;
        let span = (kernel - 1)
            .checked_mul(self.dilation[axis])
            .and_then(|n| n.checked_add(1))
            .ok_or_else(overflow)?;
        let travel = padded.checked_sub(span).ok_or_else(|| {
            TensorError::new(
                ErrorCode::ShapeMismatch,
                "conv2d filter exceeds padded input",
            )
        })?;
        Ok(travel / self.stride[axis] + 1)
    }

    /// Accepts CHW or NCHW, preserving the optional image axis.
    pub fn output_shape(
        &self,
        input: &[usize],
        filter: &[usize],
    ) -> Result<Vec<usize>, TensorError> {
        self.validate()?;
        let ([images @ .., c, h, w], [o, i, kh, kw]) = (input, filter) else {
            return Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                "conv2d expects CHW or NCHW and OIHW",
            ));
        };
        if images.len() > 1 {
            return Err(TensorError::new(
                ErrorCode::UnsupportedRank,
                "conv2d expects CHW or NCHW",
            ));
        }
        if input.contains(&0)
            || filter.contains(&0)
            || !c.is_multiple_of(self.groups)
            || !o.is_multiple_of(self.groups)
            || c / self.groups != *i
        {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "conv2d requires nonempty dimensions, C and O divisible by groups and I = C/groups",
            ));
        }
        let mut shape = images.to_vec();
        shape.extend([
            *o,
            self.spatial_extent(0, *h, *kh)?,
            self.spatial_extent(1, *w, *kw)?,
        ]);
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_and_overflow() {
        let mut p = Conv2d {
            padding: [1, 2, 0, 1],
            stride: [2, 3],
            dilation: [2, 1],
            groups: 2,
        };
        assert_eq!(
            p.output_shape(&[3, 4, 7, 8], &[6, 2, 3, 2]).unwrap(),
            [3, 6, 3, 3]
        );
        for bad in [[5, 2, 3, 2], [6, 4, 3, 2], [6, 2, 0, 2], [6, 2, 6, 2]] {
            assert!(p.output_shape(&[4, 7, 8], &bad).is_err());
        }
        assert_eq!(
            p.spatial_extent(0, usize::MAX, 1).unwrap_err().code(),
            ErrorCode::SizeOverflow
        );
        assert_eq!(
            p.spatial_extent(0, 2, usize::MAX).unwrap_err().code(),
            ErrorCode::SizeOverflow
        );
        p.stride[1] = 0;
        assert!(p.validate().is_err());
    }
}
