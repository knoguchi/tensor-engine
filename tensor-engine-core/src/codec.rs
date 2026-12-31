//! What all decoders of the column codecs `ALP` and `T64` have in common.
//!
//! These codecs belong to blocks of a column, not to tensors: the size of a
//! block depends on its values, so it can be decoded or reduced directly by a column operator.
use crate::{DType, ErrorCode, TensorError};

/// The first byte of a block of `ALP`, which stores floats.
pub const ALP: u8 = 0x9c;
/// The first byte of a block of `T64`, which stores integers.
pub const T64: u8 = 0x93;

/// How `T64` restores the values of a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T64Layout {
    /// The bytes of a value.
    pub width: usize,
    /// Whether the highest bit that is stored of a value can be its sign. Says
    /// nothing about the values: `Enum8`, for example, is stored without.
    pub is_signed: bool,
}

/// Set in [`T64_LAYOUTS`] for types with a sign. The other bits are the width.
const SIGNED: u8 = 0x80;

/// The layout for each type number in a block of `T64`, 0 where there is no such
/// type. ClickHouse assigns the numbers. This is the only list of them: kernels
/// get it as an argument.
pub const T64_LAYOUTS: [u8; 64] = {
    let mut layouts = [0; 64];
    let types: [(usize, u8); 19] = [
        (1, 1),           // UInt8
        (2, 2),           // UInt16
        (3, 4),           // UInt32
        (4, 8),           // UInt64
        (6, 1 | SIGNED),  // Int8
        (7, 2 | SIGNED),  // Int16
        (8, 4 | SIGNED),  // Int32
        (9, 8 | SIGNED),  // Int64
        (13, 2),          // Date
        (14, 4),          // DateTime
        (15, 8 | SIGNED), // DateTime64
        (17, 1),          // Enum8
        (18, 2),          // Enum16
        (19, 4 | SIGNED), // Decimal32
        (20, 8 | SIGNED), // Decimal64
        (21, 4),          // IPv4
        (22, 4 | SIGNED), // Date32
        (23, 4 | SIGNED), // Time
        (24, 8 | SIGNED), // Time64
    ];
    let mut i = 0;
    while i < types.len() {
        layouts[types[i].0] = types[i].1;
        i += 1;
    }
    layouts
};

impl T64Layout {
    /// The layout for the type number of a block. `None` if it is unknown.
    pub fn of(id: u8) -> Option<Self> {
        let layout = *T64_LAYOUTS.get(usize::from(id))?;
        (layout != 0).then_some(Self {
            width: usize::from(layout & !SIGNED),
            is_signed: layout & SIGNED != 0,
        })
    }
}

/// Checks that a block of `method`, with values of `width` bytes, can be read
/// as `dtype`. A different sign is correct: `Enum8` is `Int8` outside of `T64`.
pub fn check_dtype(method: u8, width: usize, dtype: DType) -> Result<(), TensorError> {
    if width == dtype.width() && (method == ALP) == dtype.is_float() {
        return Ok(());
    }
    Err(TensorError::new(
        ErrorCode::DTypeMismatch,
        format!("a block of the method {method:#x} with {width} bytes per value is not {dtype:?}"),
    ))
}

/// One block's extrema and counts over complete, non-NaN values.
/// Extrema are the original low bits of the requested dtype, zero-extended.
/// Both are zero when valid is zero. Negative zero sorts below positive
/// zero, but neither contributes to nonzero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockSummary {
    pub min_bits: u64,
    pub max_bits: u64,
    pub valid: u64,
    pub nonzero: u64,
}

#[doc(hidden)]
pub mod parts;
