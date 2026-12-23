use crate::{ErrorCode, TensorError};

/// Element type of a tensor. The discriminants are stable ABI codes.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    Float32 = 1,
    Float64 = 2,
    /// Positions along an axis. Not accepted by arithmetic.
    UInt32 = 3,
}

impl DType {
    /// Size of one element in bytes. This is also the required alignment.
    pub const fn size(self) -> usize {
        match self {
            DType::Float32 | DType::UInt32 => 4,
            DType::Float64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, DType::Float32 | DType::Float64)
    }
}

impl TryFrom<u32> for DType {
    type Error = TensorError;

    fn try_from(code: u32) -> Result<Self, TensorError> {
        match code {
            1 => Ok(DType::Float32),
            2 => Ok(DType::Float64),
            3 => Ok(DType::UInt32),
            _ => Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("unknown dtype code {code}"),
            )),
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for u32 {}
}

/// Rust types that can be tensor elements.
///
/// Sealed: buffer views rely on every bit pattern being valid and on the
/// type having no padding.
pub trait Element: sealed::Sealed + Copy + 'static {
    const DTYPE: DType;
}

impl Element for f32 {
    const DTYPE: DType = DType::Float32;
}

impl Element for f64 {
    const DTYPE: DType = DType::Float64;
}

impl Element for u32 {
    const DTYPE: DType = DType::UInt32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip_and_unknown_codes_fail() {
        for dtype in [DType::Float32, DType::Float64, DType::UInt32] {
            assert_eq!(DType::try_from(dtype as u32), Ok(dtype));
        }
        for code in [0, 4, u32::MAX] {
            let error = DType::try_from(code).unwrap_err();
            assert_eq!(error.code(), ErrorCode::UnsupportedDType);
        }
    }
}
