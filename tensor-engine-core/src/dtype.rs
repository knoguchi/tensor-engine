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
    /// 8-bit weights in blocks with a common scale, see [`Q8Block`]. Only
    /// for the right operand of `matmul`, `gather`, and `dequantize`.
    Q8_0 = 4,
    /// 8-bit weights. For the right operand of `matmul`, `dequantize`, and
    /// the operators that only move elements. `matmul` rounds the left
    /// operand to 8 bits too.
    Int8 = 5,
    /// For example, the channels of images. For `convert` and the operators
    /// that only move elements.
    UInt8 = 6,
}

impl DType {
    /// Required alignment of a buffer in bytes.
    pub const fn align(self) -> usize {
        match self {
            DType::Float32 | DType::UInt32 => 4,
            DType::Float64 => 8,
            DType::Q8_0 | DType::Int8 | DType::UInt8 => 1,
        }
    }

    /// The number of elements that are stored together, and their size in
    /// bytes.
    pub const fn block(self) -> (usize, usize) {
        match self {
            DType::Float32 | DType::UInt32 => (1, 4),
            DType::Float64 => (1, 8),
            DType::Int8 | DType::UInt8 => (1, 1),
            DType::Q8_0 => (Q8Block::LEN, size_of::<Q8Block>()),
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
            4 => Ok(DType::Q8_0),
            5 => Ok(DType::Int8),
            6 => Ok(DType::UInt8),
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
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for super::Q8Block {}
}

/// 32 consecutive elements of a column of a `Q8_0` matrix: element `i` is
/// `scale * values[i]`. This is the layout of `Q8_0` in GGUF files.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Block {
    /// Little-endian IEEE 754 half-precision number.
    pub scale: [u8; 2],
    pub values: [i8; 32],
}

/// Rust types that tensors are stored as.
///
/// Sealed: buffer views rely on every bit pattern being valid and on the
/// type having no padding.
pub trait Element: sealed::Sealed + Copy + 'static {
    const DTYPE: DType;
    /// The number of elements in one value of this type.
    const LEN: usize = 1;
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

impl Element for i8 {
    const DTYPE: DType = DType::Int8;
}

impl Element for u8 {
    const DTYPE: DType = DType::UInt8;
}

impl Element for Q8Block {
    const DTYPE: DType = DType::Q8_0;
    const LEN: usize = 32;
}

impl Q8Block {
    /// The scale as `Float32`, which represents it exactly.
    pub fn scale(&self) -> f32 {
        let bits = u32::from(u16::from_le_bytes(self.scale));
        let (sign, exponent, mantissa) = (bits >> 15, bits >> 10 & 0x1f, bits & 0x3ff);
        let magnitude = match exponent {
            // Zero and subnormal numbers are multiples of 2^-24.
            0 => mantissa as f32 / 16_777_216.0,
            0x1f => f32::from_bits(0x7f80_0000 | mantissa << 13),
            _ => f32::from_bits((exponent + 112) << 23 | mantissa << 13),
        };
        if sign == 1 { -magnitude } else { magnitude }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip_and_unknown_codes_fail() {
        for dtype in [
            DType::Float32,
            DType::Float64,
            DType::UInt32,
            DType::Q8_0,
            DType::Int8,
            DType::UInt8,
        ] {
            assert_eq!(DType::try_from(dtype as u32), Ok(dtype));
        }
        for code in [0, 7, u32::MAX] {
            let error = DType::try_from(code).unwrap_err();
            assert_eq!(error.code(), ErrorCode::UnsupportedDType);
        }
    }

    #[test]
    fn scales_are_half_precision_numbers() {
        let scale = |bits: u16| {
            let (scale, values) = (bits.to_le_bytes(), [0; 32]);
            Q8Block { scale, values }.scale()
        };
        assert_eq!(scale(0x3c00), 1.0);
        assert_eq!(scale(0xc000), -2.0);
        assert_eq!(scale(0x3555), 0.333_251_95);
        assert_eq!(scale(0x7bff), 65504.0);
        assert_eq!(scale(0x0001), 2f32.powi(-24));
        assert_eq!(scale(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(scale(0x8000).to_bits(), (-0f32).to_bits());
        assert_eq!(scale(0x7c00), f32::INFINITY);
        assert!(scale(0x7e00).is_nan());
    }
}
