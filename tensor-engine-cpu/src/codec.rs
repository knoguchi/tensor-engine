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
use tensor_engine_core::{ErrorCode, TensorError};

const ALP: u8 = 0x9c;
const T64: u8 = 0x93;

/// The values of an `ALP` block that are encoded together.
const VECTOR: usize = 1024;

/// The values of a `T64` matrix.
const MATRIX: usize = 64;

/// Decodes a block into `output`, which must have the size of its values.
///
/// On error discard the output. An error tells that the block is corrupted,
/// or of another codec.
pub fn decode(block: &[u8], output: &mut [u8]) -> Result<(), TensorError> {
    let mut reader = Reader(block);
    let method = reader.u8()?;
    if reader.u32()? as usize != block.len() || reader.u32()? as usize != output.len() {
        return Err(corrupted("the header has other sizes than the block"));
    }
    match method {
        ALP => decode_alp(reader, output),
        T64 => decode_t64(reader, output),
        _ => Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            format!("no decoder for blocks of the method {method:#x}"),
        )),
    }
}

fn corrupted(what: &str) -> TensorError {
    TensorError::new(
        ErrorCode::InvalidBuffer,
        format!("the encoded block is corrupted: {what}"),
    )
}

/// The rest of a block.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8], TensorError> {
        let (bytes, rest) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| corrupted("it ends too early"))?;
        self.0 = rest;
        Ok(bytes)
    }

    /// A number of `width` bytes, at most 8.
    fn number(&mut self, width: usize) -> Result<u64, TensorError> {
        Ok(load(self.bytes(width)?))
    }

    fn u8(&mut self) -> Result<u8, TensorError> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, TensorError> {
        Ok(self.number(2)? as u16)
    }

    fn u32(&mut self) -> Result<u32, TensorError> {
        Ok(self.number(4)? as u32)
    }
}

fn load(bytes: &[u8]) -> u64 {
    let mut value = [0; 8];
    value[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(value)
}

fn store(output: &mut [u8], value: u64) {
    let width = output.len();
    output.copy_from_slice(&value.to_le_bytes()[..width]);
}

/// The lowest `bits` bits.
fn low_bits(bits: u32) -> u64 {
    u64::MAX.checked_shr(64 - bits).unwrap_or(0)
}

const POWERS: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];
const INVERSE_POWERS: [f64; 19] = [
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];

/// 1024 integers of `width` bytes packed with `bits` bits each. The words of
/// `1024 / (8 * width)` lanes are interleaved.
struct Packed<'a> {
    data: &'a [u8],
    width: usize,
    bits: u32,
}

impl<'a> Packed<'a> {
    fn read(reader: &mut Reader<'a>, width: usize, bits: u32) -> Result<Self, TensorError> {
        Ok(Self {
            data: reader.bytes(VECTOR / 8 * bits as usize)?,
            width,
            bits,
        })
    }

    fn get(&self, index: usize) -> u64 {
        if self.bits == 0 {
            return 0;
        }
        let word_bits = 8 * self.width;
        let lanes = VECTOR / word_bits;
        let bit = index / lanes * self.bits as usize;
        let (word, shift) = (bit / word_bits, bit % word_bits);
        let word_at = |number: usize| {
            let at = (number * lanes + index % lanes) * self.width;
            load(&self.data[at..at + self.width])
        };
        let mut value = word_at(word) >> shift;
        if shift + self.bits as usize > word_bits {
            value |= word_at(word + 1) << (word_bits - shift);
        }
        value & low_bits(self.bits)
    }
}

fn decode_alp(mut reader: Reader<'_>, output: &mut [u8]) -> Result<(), TensorError> {
    let meta = reader.u8()?;
    let width = reader.u8()? as usize;
    if meta & !0x10 != 1
        || !matches!(width, 4 | 8)
        || reader.u16()? as usize != VECTOR
        || !output.len().is_multiple_of(width)
    {
        return Err(corrupted("the header of ALP"));
    }
    if meta & 0x10 != 0 {
        return decode_alp_split(reader, output, width);
    }

    let exponents = if width == 4 { 10 } else { 19 };
    for values in output.chunks_mut(VECTOR * width) {
        let exponent = reader.u8()?;
        if exponent == u8::MAX {
            values.copy_from_slice(reader.bytes(values.len())?);
            continue;
        }
        let fraction = reader.u8()?;
        let exceptions = reader.u16()?;
        let bits = reader.u8()?;
        let base = reader.number(8)?;
        if exponent >= exponents || fraction >= exponents || bits > 64 {
            return Err(corrupted("the header of a vector"));
        }
        let packed = Packed::read(&mut reader, 8, bits.into())?;
        for (i, value) in values.chunks_exact_mut(width).enumerate() {
            let integer = packed.get(i).wrapping_add(base) as i64;
            // Two products, as the encoder checks them, for the same bits.
            let decoded =
                integer as f64 * POWERS[fraction as usize] * INVERSE_POWERS[exponent as usize];
            if width == 4 {
                store(value, (decoded as f32).to_bits().into());
            } else {
                store(value, decoded.to_bits());
            }
        }
        patch(&mut reader, values, width, exceptions)?;
    }
    finish(&reader)
}

fn decode_alp_split(
    mut reader: Reader<'_>,
    output: &mut [u8],
    width: usize,
) -> Result<(), TensorError> {
    let left_bits = u32::from(reader.u8()?);
    let entries = reader.u8()?;
    if !(1..=16).contains(&left_bits) || !(1..=8).contains(&entries) {
        return Err(corrupted("the header of the dictionary"));
    }
    let mut dictionary = Vec::with_capacity(entries.into());
    for _ in 0..entries {
        let entry = u32::from(reader.u16()?);
        if entry >> left_bits != 0 {
            return Err(corrupted("an entry of the dictionary"));
        }
        dictionary.push(u64::from(entry));
    }
    let index_bits = (entries - 1).checked_ilog2().map_or(0, |log| log + 1);
    let right_bits = 8 * width as u32 - left_bits;

    for values in output.chunks_mut(VECTOR * width) {
        let exceptions = reader.u16()?;
        if exceptions == u16::MAX {
            values.copy_from_slice(reader.bytes(values.len())?);
            continue;
        }
        let indices = Packed::read(&mut reader, 2, index_bits)?;
        let right = Packed::read(&mut reader, width, right_bits)?;
        for (i, value) in values.chunks_exact_mut(width).enumerate() {
            let left = dictionary
                .get(indices.get(i) as usize)
                .ok_or_else(|| corrupted("an index into the dictionary"))?;
            store(value, left << right_bits | right.get(i));
        }
        patch(&mut reader, values, width, exceptions)?;
    }
    finish(&reader)
}

/// Writes the values that are stored as they are over what was decoded there.
fn patch(
    reader: &mut Reader<'_>,
    values: &mut [u8],
    width: usize,
    exceptions: u16,
) -> Result<(), TensorError> {
    for _ in 0..exceptions {
        let at = reader.u16()? as usize * width;
        let value = reader.bytes(width)?;
        values
            .get_mut(at..at + width)
            .ok_or_else(|| corrupted("the position of an exception"))?
            .copy_from_slice(value);
    }
    Ok(())
}

fn finish(reader: &Reader<'_>) -> Result<(), TensorError> {
    if reader.0.is_empty() {
        Ok(())
    } else {
        Err(corrupted("it has bytes after the last value"))
    }
}

/// How the bits that are stored of a value become the value.
struct Restore {
    /// Set in the stored bits of the values of the second group. 0 if there
    /// is one group.
    flag: u64,
    first: Group,
    second: Group,
}

struct Group {
    /// Where the stored bits go. `None` leaves them at the bottom.
    mask: Option<u64>,
    /// The bits that all values of the group have.
    common: u64,
}

impl Restore {
    fn value(&self, stored: u64) -> u64 {
        let group = if self.flag & stored != 0 {
            &self.second
        } else {
            &self.first
        };
        match group.mask {
            None => stored | group.common,
            Some(mask) => deposit(stored & !self.flag, mask) | group.common,
        }
    }
}

/// Moves the lowest bits of `value` to the bits set in `mask`, in order.
fn deposit(mut value: u64, mut mask: u64) -> u64 {
    let mut result = 0;
    while mask != 0 {
        if value & 1 != 0 {
            result |= mask & mask.wrapping_neg();
        }
        value >>= 1;
        mask &= mask - 1;
    }
    result
}

/// The bytes of a value of a type of `T64`, and whether it has a sign.
fn t64_type(id: u8) -> Option<(usize, bool)> {
    Some(match id {
        1 | 17 => (1, false),
        2 | 13 | 18 => (2, false),
        3 | 14 | 21 => (4, false),
        4 => (8, false),
        6 => (1, true),
        7 => (2, true),
        8 | 19 | 22 | 23 => (4, true),
        9 | 15 | 20 | 24 => (8, true),
        _ => return None,
    })
}

fn decode_t64(mut reader: Reader<'_>, output: &mut [u8]) -> Result<(), TensorError> {
    let cookie = reader.u8()?;
    let by_bits = cookie & 0x80 != 0;
    let (width, signed) =
        t64_type(cookie & 0x3f).ok_or_else(|| corrupted("the type of the values"))?;

    // Bytes before the first value, if the block has a part of one.
    let (prefix, output) = output.split_at_mut(output.len() % width);
    prefix.copy_from_slice(reader.bytes(prefix.len())?);
    if output.is_empty() {
        return finish(&reader);
    }

    let (bits, restore) = if cookie & 0x40 != 0 {
        masks(&mut reader, width, signed)?
    } else {
        range(&mut reader, width, signed)?
    };
    for values in output.chunks_mut(MATRIX * width) {
        let matrix = reader.bytes(8 * bits as usize)?;
        // Of the values, the lowest bytes are stored as they are, unless the
        // variant stores all by bits.
        let whole_bytes = if by_bits { 0 } else { bits as usize / 8 };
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
    finish(&reader)
}

/// The number of bits stored per value, from the least and the greatest value.
fn range(
    reader: &mut Reader<'_>,
    width: usize,
    signed: bool,
) -> Result<(u32, Restore), TensorError> {
    let (min, max) = (reader.number(8)?, reader.number(8)?);
    let crosses_zero = signed && (min as i64) < 0 && max as i64 >= 0;
    let bits = if crosses_zero {
        // One more bit for the sign.
        65 - max.max(!min).leading_zeros()
    } else {
        64 - (min ^ max).leading_zeros()
    };
    if bits as usize > 8 * width {
        return Err(corrupted("the range of the values"));
    }
    let high = !low_bits(bits);
    let group = |common| Group { mask: None, common };
    let restore = if crosses_zero && bits < 64 {
        Restore {
            flag: 1 << (bits - 1),
            first: group(max & high),
            second: group(min & high),
        }
    } else {
        Restore {
            flag: 0,
            first: group(min & high),
            second: group(0),
        }
    };
    Ok((bits, restore))
}

/// The number of bits stored per value, from the bits that differ among them.
fn masks(
    reader: &mut Reader<'_>,
    width: usize,
    signed: bool,
) -> Result<(u32, Restore), TensorError> {
    let mask = reader.number(width)?;
    let negative_mask = reader.number(width)?;
    let common = reader.number(width)?;
    let negative_common = reader.number(width)?;
    let mut bits = mask.count_ones().max(negative_mask.count_ones());
    let mut flag = 0;
    if signed && negative_mask | negative_common != 0 && (bits as usize) < 8 * width {
        flag = 1 << bits;
        bits += 1;
    }
    let restore = Restore {
        flag,
        first: Group {
            mask: Some(mask),
            common,
        },
        second: Group {
            mask: Some(negative_mask),
            common: negative_common,
        },
    };
    Ok((bits, restore))
}
