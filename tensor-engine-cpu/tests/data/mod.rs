//! Blocks that ClickHouse wrote, see generate.py.

pub struct Encoded {
    pub name: String,
    pub block: Vec<u8>,
    /// The bytes of the values, and their hash.
    pub decoded_bytes: usize,
    pub hash: u64,
}

pub fn blocks() -> Vec<Encoded> {
    let mut rest: &[u8] = include_bytes!("blocks.bin");
    let mut blocks = Vec::new();
    while !rest.is_empty() {
        let end = rest.iter().position(|&byte| byte == b'\n').unwrap();
        let line = std::str::from_utf8(&rest[..end]).unwrap();
        let [name, size, decoded, hash] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("the line {line}")
        };
        let (block, next) = rest[end + 1..].split_at(size.parse().unwrap());
        rest = next;
        blocks.push(Encoded {
            name: name.into(),
            block: block.into(),
            decoded_bytes: decoded.parse().unwrap(),
            hash: u64::from_str_radix(hash, 16).unwrap(),
        });
    }
    blocks
}

/// FNV-1a.
pub fn hash(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// The block of a type of 8 bytes of `T64`, with `prefix` before its values,
/// as ClickHouse writes it if the block does not start at a value.
pub fn with_prefix(block: &[u8], decoded_bytes: usize, prefix: &[u8]) -> Vec<u8> {
    let mut result = block[..10].to_vec();
    result.extend(prefix);
    result.extend(&block[10..]);
    let size = result.len() as u32;
    result[1..5].copy_from_slice(&size.to_le_bytes());
    let decoded = (decoded_bytes + prefix.len()) as u32;
    result[5..9].copy_from_slice(&decoded.to_le_bytes());
    result
}

/// Corrupted blocks: each is `block` cut short, longer, or with a byte changed.
/// Its header has the size that it has.
pub fn corrupt(block: &[u8]) -> Vec<Vec<u8>> {
    let mut results = Vec::new();
    for bytes in [9, 10, 13, 14, 20, block.len() / 2, block.len() - 1] {
        results.push(block[..bytes.min(block.len())].to_vec());
    }
    results.push([block, &[0]].concat());
    for at in (9..block.len()).take(48).chain([block.len() - 1]) {
        for change in [1, 0x40, 0xff] {
            let mut result = block.to_vec();
            result[at] ^= change;
            results.push(result);
        }
    }
    for result in &mut results {
        let size = result.len() as u32;
        result[1..5].copy_from_slice(&size.to_le_bytes());
    }
    results
}
