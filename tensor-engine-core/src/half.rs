//! Two-byte storage for Float32 values. Conversion is independent of the
//! host rounding mode. NaNs retain their sign and high payload bits.
use crate::{DType, Element, Encoding};

macro_rules! storage {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name(pub u16);

        impl Element for $name {
            const DTYPE: DType = DType::Float32;
            const ENCODING: Encoding = Encoding::$name;
        }
    };
}
storage!(Float16);
storage!(BFloat16);

impl From<BFloat16> for f32 {
    fn from(x: BFloat16) -> Self {
        Self::from_bits(u32::from(x.0) << 16)
    }
}

impl From<f32> for BFloat16 {
    fn from(x: f32) -> Self {
        let bits = x.to_bits();
        if x.is_nan() {
            return Self((bits >> 16) as u16 | 0x40);
        }
        // Half a unit minus one, plus the parity of the retained bit.
        Self(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16)
    }
}

impl From<Float16> for f32 {
    fn from(x: Float16) -> Self {
        let bits = u32::from(x.0);
        let (exp, frac) = (bits >> 10 & 31, bits & 1023);
        let magnitude = match exp {
            0 => (frac as f32 / 16_777_216.0).to_bits(),
            31 => 0x7f80_0000 | frac << 13,
            _ => (exp + 112) << 23 | frac << 13,
        };
        Self::from_bits(((bits & 0x8000) << 16) | magnitude)
    }
}

impl From<f32> for Float16 {
    fn from(x: f32) -> Self {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let frac = bits & 0x7f_ffff;
        let exp = bits >> 23 & 255;
        let rounded = match exp {
            255 if frac != 0 => 0x7e00 | (frac >> 13),
            143.. => 0x7c00,
            // Round the entire magnitude so carries can reach the exponent.
            113..=142 => {
                let v = ((exp - 112) << 23) | frac;
                (v + 0xfff + ((v >> 13) & 1)) >> 13
            }
            // Subnormal output in units of 2^-24, including the halfway
            // cases at zero and at the smallest normal.
            102..=112 => {
                let shift = 126 - exp;
                let v = frac | 0x80_0000;
                (v + (1 << (shift - 1)) - 1 + ((v >> shift) & 1)) >> shift
            }
            _ => 0,
        };
        Self(sign | rounded as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bit_patterns_round_trip_except_quieting_nan() {
        for bits in 0..=u16::MAX {
            let x = f32::from(Float16(bits));
            assert_eq!(
                Float16::from(x).0,
                if x.is_nan() { bits | 512 } else { bits }
            );
            let y = f32::from(BFloat16(bits));
            assert_eq!(
                BFloat16::from(y).0,
                if y.is_nan() { bits | 64 } else { bits }
            );
        }
    }

    #[test]
    fn ties_and_overflow() {
        for i in 0..0x7bff {
            let mid = (f32::from(Float16(i)) + f32::from(Float16(i + 1))) * 0.5;
            assert_eq!(Float16::from(mid).0, i + (i & 1));
            assert_eq!(Float16::from(mid.next_down()).0, i);
            assert_eq!(Float16::from(mid.next_up()).0, i + 1);
        }
        for i in 0..0x7f80u16 {
            let mid = f32::from_bits((u32::from(i) << 16) | 0x8000);
            assert_eq!(BFloat16::from(mid).0, i + (i & 1));
        }
        assert_eq!(Float16::from(-65520.).0, 0xfc00);
        assert_eq!(Float16::from(65519.).0, 0x7bff);
        assert_eq!(Float16::from(f32::from_bits(0x7f80_0001)).0, 0x7e00);
        assert_eq!(BFloat16::from(f32::from_bits(0xff80_0001)).0, 0xffc0);
    }
}
