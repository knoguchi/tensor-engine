use crate::{Encoding, ErrorCode, TensorError};

/// What an element of a tensor is. How the elements are stored is a separate
/// property, [`Encoding`]. The discriminants are stable ABI codes.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    Float32 = 1,
    Float64 = 2,
    /// Positions along an axis. Not accepted by arithmetic, like all integers.
    UInt32 = 3,
    // 4 was a type before encodings were separate.
    /// Also 8-bit weights: for the right operand of `matmul`, which rounds the
    /// left operand to 8 bits too, and for `dequantize`.
    Int8 = 5,
    /// For example, the channels of images.
    UInt8 = 6,
    Int16 = 7,
    Int32 = 8,
    Int64 = 9,
    UInt16 = 10,
    UInt64 = 11,
}

impl DType {
    pub const ALL: [DType; 10] = [
        DType::Float32,
        DType::Float64,
        DType::Int8,
        DType::Int16,
        DType::Int32,
        DType::Int64,
        DType::UInt8,
        DType::UInt16,
        DType::UInt32,
        DType::UInt64,
    ];

    /// The bytes of an element that is not encoded, and its alignment.
    pub const fn width(self) -> usize {
        match self {
            DType::Int8 | DType::UInt8 => 1,
            DType::Int16 | DType::UInt16 => 2,
            DType::Float32 | DType::Int32 | DType::UInt32 => 4,
            DType::Float64 | DType::Int64 | DType::UInt64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, DType::Float32 | DType::Float64)
    }
}

impl TryFrom<u32> for DType {
    type Error = TensorError;

    fn try_from(code: u32) -> Result<Self, TensorError> {
        let dtype = DType::ALL.into_iter().find(|&dtype| dtype as u32 == code);
        dtype.ok_or_else(|| {
            TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("unknown dtype code {code}"),
            )
        })
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for u32 {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for u16 {}
    impl Sealed for u64 {}
    impl Sealed for super::Q8Block {}
}

/// 32 consecutive elements of a column of a matrix in [`Encoding::Q8_0`]: element `i` is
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
    const ENCODING: Encoding = Encoding::Plain;
    /// The number of elements in one value of this type.
    const LEN: usize = 1;
}

macro_rules! impl_element {
    ($($element:ty => $dtype:ident,)*) => {$(
        impl Element for $element {
            const DTYPE: DType = DType::$dtype;
        }
    )*};
}

impl_element! {
    f32 => Float32,
    f64 => Float64,
    i8 => Int8,
    i16 => Int16,
    i32 => Int32,
    i64 => Int64,
    u8 => UInt8,
    u16 => UInt16,
    u32 => UInt32,
    u64 => UInt64,
}

impl Element for Q8Block {
    const DTYPE: DType = DType::Float32;
    const ENCODING: Encoding = Encoding::Q8_0;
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
        for dtype in DType::ALL {
            assert_eq!(DType::try_from(dtype as u32), Ok(dtype));
        }
        // 4 was the code of `Q8_0`.
        for code in [0, 4, 12, u32::MAX] {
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
