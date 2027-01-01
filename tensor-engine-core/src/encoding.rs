use crate::{DType, Element, ErrorCode, Q8Block, TensorError};

/// How the elements of a tensor are stored. The type of the elements is a
/// separate property, [`DType`]. The discriminants are stable ABI codes.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Encoding {
    /// One after another, as numbers of the type.
    #[default]
    Plain = 0,
    /// `Float32` rounded to 8 bits, in blocks with a common scale, see
    /// [`Q8Block`]. Of fixed size, so it is an operand: the right one of
    /// `matmul`, which reads the blocks as they are, and that of `gather` and
    /// `dequantize`.
    Q8_0 = 1,
    /// Native-endian IEEE binary16, widened to Float32 on read.
    Float16 = 2,
    /// Native-endian high 16 bits of a rounded Float32.
    BFloat16 = 3,
}

impl Encoding {
    pub const fn is_half(self) -> bool {
        matches!(self, Self::Float16 | Self::BFloat16)
    }

    /// Whether elements of the type can be stored like this.
    pub const fn supports(self, dtype: DType) -> bool {
        match self {
            Encoding::Plain => true,
            Self::Float16 | Self::BFloat16 | Encoding::Q8_0 => matches!(dtype, DType::Float32),
        }
    }

    /// The number of elements that are stored together, and their size in
    /// bytes.
    pub const fn block(self, dtype: DType) -> (usize, usize) {
        match self {
            Self::Float16 | Self::BFloat16 => (1, 2),
            Encoding::Plain => (1, dtype.width()),
            Encoding::Q8_0 => (Q8Block::LEN, size_of::<Q8Block>()),
        }
    }

    /// Required alignment of a buffer in bytes.
    pub const fn align(self, dtype: DType) -> usize {
        match self {
            Self::Float16 | Self::BFloat16 => 2,
            Encoding::Plain => dtype.width(),
            Encoding::Q8_0 => align_of::<Q8Block>(),
        }
    }
}

impl TryFrom<u32> for Encoding {
    type Error = TensorError;

    fn try_from(code: u32) -> Result<Self, TensorError> {
        match code {
            0 => Ok(Encoding::Plain),
            1 => Ok(Encoding::Q8_0),
            2 => Ok(Self::Float16),
            3 => Ok(Self::BFloat16),
            _ => Err(TensorError::new(
                ErrorCode::UnsupportedDType,
                format!("unknown encoding code {code}"),
            )),
        }
    }
}
