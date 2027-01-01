//! Blocks of the column codecs `ALP` and `T64`, as ClickHouse stores them.
//!
//! A block starts with the method byte of its codec, its size and the size of
//! its values, both `u32`. All numbers are little-endian. `ALP` holds floats:
//! decimals as integers, or a dictionary of their high bits. `T64` holds
//! integers without the bits that are the same in all of them, in matrices of
//! 64 values. The formats are described in ClickHouse, in
//! `CompressionCodecALP.cpp` and `CompressionCodecT64.cpp`.
//!
//! The kernels in `tensor-engine-cuda/kernels/codec.cu` decode the same blocks.
use tensor_engine_core::codec::{
    BlockSummary,
    parts::{MATRIX, Part, VECTOR, load, visit},
};
use tensor_engine_core::{DType, ErrorCode, TensorError};

/// Decodes a block into `output`, which must have the size of its values.
///
/// `dtype` is what the values are read as. It has to have the width that the
/// block tells, and to be a float for `ALP` and an integer for `T64`.
///
/// On error discard the output. An error tells that the block is corrupted,
/// of another type or of another codec.
pub fn decode(block: &[u8], dtype: DType, output: &mut [u8]) -> Result<(), TensorError> {
    let bytes = output.len();
    process(block, dtype, bytes, &mut Sink::Plain(output))
}

/// Reduce an encoded block with at most one ALP vector or T64 matrix
/// in scratch. Ignore any T64 prefix before the first complete value.
pub fn summarize(
    block: &[u8],
    dtype: DType,
    decoded_bytes: usize,
) -> Result<BlockSummary, TensorError> {
    match dtype {
        DType::Float32 => summary_with::<{ VECTOR * 4 }>(block, dtype, decoded_bytes),
        DType::Float64 => summary_with::<{ VECTOR * 8 }>(block, dtype, decoded_bytes),
        _ => summary_with::<{ MATRIX * 8 }>(block, dtype, decoded_bytes),
    }
}

// Isolate the stack frames so integer blocks do not reserve a float vector.
#[inline(never)]
fn summary_with<const N: usize>(
    block: &[u8],
    dtype: DType,
    decoded_bytes: usize,
) -> Result<BlockSummary, TensorError> {
    let mut result = BlockSummary::default();
    let mut scratch = [0u8; N];
    process(
        block,
        dtype,
        decoded_bytes,
        &mut Sink::Summary {
            result: &mut result,
            scratch: &mut scratch,
            dtype,
        },
    )?;
    Ok(result)
}

/// Reference reduction for little-endian values from a decoded block.
pub fn summarize_plain(values: &[u8], dtype: DType) -> BlockSummary {
    let mut result = BlockSummary::default();
    accumulate(&mut result, &values[values.len() % dtype.width()..], dtype);
    result
}

fn accumulate(result: &mut BlockSummary, values: &[u8], dtype: DType) {
    let width = dtype.width();
    let signed = matches!(
        dtype,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
    );
    let compare = |x: u64, y: u64| match dtype {
        DType::Float32 => f32::from_bits(x as u32).total_cmp(&f32::from_bits(y as u32)),
        DType::Float64 => f64::from_bits(x).total_cmp(&f64::from_bits(y)),
        _ if signed => {
            let sign = 1u64 << (width * 8 - 1);
            (x ^ sign).cmp(&(y ^ sign))
        }
        _ => x.cmp(&y),
    };
    for bytes in values.chunks_exact(width) {
        let bits = load(bytes);
        let zero = match dtype {
            DType::Float32 => {
                let x = f32::from_bits(bits as u32);
                if x.is_nan() {
                    continue;
                }
                x == 0.
            }
            DType::Float64 => {
                let x = f64::from_bits(bits);
                if x.is_nan() {
                    continue;
                }
                x == 0.
            }
            _ => bits == 0,
        };
        if result.valid == 0 || compare(bits, result.min_bits).is_lt() {
            result.min_bits = bits;
        }
        if result.valid == 0 || compare(bits, result.max_bits).is_gt() {
            result.max_bits = bits;
        }
        result.valid += 1;
        result.nonzero += u64::from(!zero);
    }
}

enum Sink<'a> {
    Plain(&'a mut [u8]),
    Summary {
        result: &'a mut BlockSummary,
        scratch: &'a mut [u8],
        dtype: DType,
    },
}

impl Sink<'_> {
    fn next(&mut self, n: usize) -> &mut [u8] {
        match self {
            Self::Plain(dst) => {
                let (head, rest) = std::mem::take(dst).split_at_mut(n);
                *dst = rest;
                head
            }
            Self::Summary { scratch, .. } => &mut scratch[..n],
        }
    }
    fn commit(&mut self, n: usize) {
        if let Self::Summary {
            result,
            scratch,
            dtype,
        } = self
        {
            accumulate(result, &scratch[..n], *dtype);
        }
    }
}

fn store(output: &mut [u8], value: u64) {
    let width = output.len();
    output.copy_from_slice(&value.to_le_bytes()[..width]);
}

fn process(
    block: &[u8],
    dtype: DType,
    size: usize,
    sink: &mut Sink<'_>,
) -> Result<(), TensorError> {
    let width = dtype.width();
    visit(block, dtype, size, |n, part, exceptions| {
        let values = sink.next(n);
        match part {
            Part::Prefix(bytes) => {
                values.copy_from_slice(bytes);
                return Ok(());
            }
            Part::Raw(bytes) => values.copy_from_slice(bytes),
            Part::Decimal {
                packed,
                base,
                scale,
                inverse,
            } => {
                for (i, value) in values.chunks_exact_mut(width).enumerate() {
                    let integer = packed.get(i).wrapping_add(base) as i64;
                    // Two products, as the encoder checks them, for the same bits.
                    let decoded = integer as f64 * scale * inverse;
                    if width == 4 {
                        store(value, (decoded as f32).to_bits().into());
                    } else {
                        store(value, decoded.to_bits());
                    }
                }
            }
            Part::Split {
                indices,
                right,
                dictionary,
            } => {
                for (i, value) in values.chunks_exact_mut(width).enumerate() {
                    let left = dictionary.get(indices.get(i) as usize).ok_or_else(|| {
                        TensorError::new(ErrorCode::InvalidBuffer, "invalid ALP dictionary index")
                    })?;
                    store(value, left << right.bits | right.get(i));
                }
            }
            Part::Matrix {
                matrix,
                whole_bytes,
                bits,
                restore,
            } => {
                for (i, value) in values.chunks_exact_mut(width).enumerate() {
                    let mut stored = 0;
                    for byte in 0..whole_bytes {
                        stored |= u64::from(matrix[MATRIX * byte + i]) << (8 * byte);
                    }
                    for bit in 8 * whole_bytes..bits as usize {
                        stored |= u64::from(matrix[8 * bit + i / 8] >> (i % 8) & 1) << bit;
                    }
                    store(value, restore.value(stored));
                }
            }
        }
        for patch in exceptions.chunks_exact(width + 2) {
            let at = load(&patch[..2]) as usize * width;
            values[at..at + width].copy_from_slice(&patch[2..]);
        }
        sink.commit(n);
        Ok(())
    })
}
