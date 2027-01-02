//! Byte ranges in locally supplied packed checkpoints. Decode only complete blocks.
use super::{Result, json};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
use tensor_engine_core::Float16;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Deserialize)]
pub(super) enum Format {
    F32,
    BF16,
    F16,
    I64,
    Q8_0,
    IQ4_NL,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl Format {
    pub fn geometry(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::BF16 | Self::F16 => (1, 2),
            Self::I64 => (1, 8),
            Self::Q8_0 => (32, 34),
            Self::IQ4_NL => (32, 18),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
        }
    }

    fn unpack(self, block: &[u8], dest: &mut Vec<f32>) {
        fn half(b: &[u8]) -> f32 {
            Float16(u16::from_le_bytes([b[0], b[1]])).into()
        }
        match self {
            Self::F32 => dest.push(f32::from_le_bytes(block.try_into().unwrap())),
            Self::BF16 => dest.push(f32::from_bits(
                u32::from(u16::from_le_bytes(block.try_into().unwrap())) << 16,
            )),
            Self::F16 => dest.push(half(block)),
            Self::Q8_0 => {
                let scale = half(block);
                dest.extend(block[2..].iter().map(|&q| scale * f32::from(q as i8)));
            }
            Self::IQ4_NL => {
                const LEVELS: [i8; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                let scale = half(block);
                for shift in [0, 4] {
                    dest.extend(
                        block[2..]
                            .iter()
                            .map(|&q| scale * f32::from(LEVELS[usize::from((q >> shift) & 15)])),
                    );
                }
            }
            Self::Q4_K | Self::Q5_K => {
                let d = half(block);
                let dm = half(&block[2..]);
                let scales = &block[4..16];
                let five = matches!(self, Self::Q5_K);
                let lo = if five { &block[48..] } else { &block[16..] };
                for g in 0..8 {
                    let (scale, min) = if g < 4 {
                        (scales[g] & 63, scales[g + 4] & 63)
                    } else {
                        (
                            (scales[g + 4] & 15) | ((scales[g - 4] >> 2) & 48),
                            (scales[g + 4] >> 4) | ((scales[g] >> 2) & 48),
                        )
                    };
                    let scale = d * f32::from(scale);
                    let min = dm * f32::from(min);
                    for i in 0..32 {
                        let q = (lo[g / 2 * 32 + i] >> (g % 2 * 4)) & 15;
                        let high = if five {
                            ((block[16 + i] >> g) & 1) << 4
                        } else {
                            0
                        };
                        dest.push(scale * f32::from(q | high) - min);
                    }
                }
            }
            Self::Q6_K => {
                let d = half(&block[208..]);
                for group in 0..8 {
                    for i in 0..32 {
                        let lo = (block[(group / 4 * 2 + group % 2) * 32 + i]
                            >> (group % 4 / 2 * 4))
                            & 15;
                        let hi = (block[128 + group / 4 * 32 + i] >> (group % 4 * 2)) & 3;
                        let q = i32::from(lo | (hi << 4)) - 32;
                        let scale = d * f32::from(block[192 + group * 2 + i / 16] as i8);
                        dest.push(scale * q as f32);
                    }
                }
            }
            Self::I64 => unreachable!("I64 is read as hash constants"),
        }
    }
}

#[derive(Deserialize)]
pub(super) struct Segment {
    file: usize,
    offset: u64,
    format: Format,
    elements: usize,
}

#[derive(Deserialize)]
pub(super) struct Tensor {
    pub shape: Vec<usize>,
    groups: usize,
    segments: Vec<Segment>,
}

#[derive(Deserialize)]
pub(super) struct Index {
    files: Vec<PathBuf>,
    tensors: HashMap<String, Tensor>,
}

pub(super) fn open(root: &Path) -> Result<(Vec<File>, HashMap<String, Tensor>, u64)> {
    let index: Index = json(&root.join("packed-checkpoint.json"))?;
    let files = index
        .files
        .iter()
        .map(|p| File::open(root.join(p)))
        .collect::<std::io::Result<Vec<_>>>()?;
    let lengths = files
        .iter()
        .map(|file| file.metadata().map(|m| m.len()))
        .collect::<std::io::Result<Vec<_>>>()?;
    for (name, tensor) in &index.tensors {
        if !tensor.validate(&lengths) {
            return Err(format!("invalid packed ranges for {name}").into());
        }
    }
    Ok((files, index.tensors, lengths.iter().sum()))
}

impl Tensor {
    fn validate(&self, lengths: &[u64]) -> bool {
        let size = self.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b));
        let group = self
            .segments
            .iter()
            .try_fold(0usize, |a, s| a.checked_add(s.elements));
        self.groups > 0
            && size
                .is_some_and(|n| n > 0 && group.and_then(|g| g.checked_mul(self.groups)) == Some(n))
            && self.segments.iter().all(|s| {
                let (n, bytes) = s.format.geometry();
                s.elements > 0
                    && s.elements.is_multiple_of(n)
                    && (s.elements / n)
                        .checked_mul(bytes)
                        .and_then(|b| b.checked_mul(self.groups))
                        .and_then(|b| s.offset.checked_add(b as u64))
                        .zip(lengths.get(s.file))
                        .is_some_and(|(end, len)| end <= *len)
            })
    }

    pub fn integers(&self, files: &mut [File], bytes: &mut u64) -> Result<Vec<i64>> {
        let [s] = self.segments.as_slice() else {
            return Err("invalid hash constants".into());
        };
        if !matches!(s.format, Format::I64) || self.groups != 1 {
            return Err("invalid hash constant storage".into());
        }
        let data = read(files, s, s.offset, s.elements * 8, bytes)?;
        Ok(data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }

    pub fn decode(
        &self,
        files: &mut [File],
        start: usize,
        count: usize,
        bytes: &mut u64,
    ) -> Result<Vec<f32>> {
        let group_size: usize = self.segments.iter().map(|s| s.elements).sum();
        if start
            .checked_add(count)
            .is_none_or(|end| end > self.groups * group_size)
        {
            return Err("outside packed tensor".into());
        }
        let mut dest = Vec::new();
        dest.try_reserve_exact(count)?;
        let mut pos = start;
        let end = start + count;
        let mut partial = Vec::with_capacity(256);
        while pos < end {
            let group = pos / group_size;
            let mut base = group * group_size;
            for s in &self.segments {
                let stop = (base + s.elements).min(end);
                if pos < stop {
                    let (n, width) = s.format.geometry();
                    if matches!(s.format, Format::I64) {
                        return Err("expected floating-point packed weights".into());
                    }
                    let first = (pos - base) / n;
                    let last = (stop - base).div_ceil(n);
                    let offset = s.offset + ((group * (s.elements / n) + first) * width) as u64;
                    let data = read(files, s, offset, (last - first) * width, bytes)?;
                    for (i, block) in data.chunks_exact(width).enumerate() {
                        let begin = base + (first + i) * n;
                        if begin >= pos && begin + n <= stop {
                            s.format.unpack(block, &mut dest);
                        } else {
                            partial.clear();
                            s.format.unpack(block, &mut partial);
                            dest.extend_from_slice(
                                &partial[pos.saturating_sub(begin)..(stop - begin).min(n)],
                            );
                        }
                    }
                    pos = stop;
                }
                base += s.elements;
            }
        }
        Ok(dest)
    }
}

fn read(
    files: &mut [File],
    s: &Segment,
    offset: u64,
    size: usize,
    bytes: &mut u64,
) -> Result<Vec<u8>> {
    let mut block = Vec::new();
    block.try_reserve_exact(size)?;
    block.resize(size, 0);
    let file = &mut files[s.file];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut block)?;
    *bytes += size as u64;
    Ok(block)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_blocks_match_gguf_reference() {
        // FNV-1a of gguf.quants.dequantize for these synthetic blocks.
        for (format, expected) in [
            (Format::Q8_0, 0xdd9325a5da62d03a),
            (Format::IQ4_NL, 0xc0858c7c1f180641),
            (Format::Q4_K, 0xc4a16cd10f218714),
            (Format::Q5_K, 0x94e8bf5b4ab16084),
            (Format::Q6_K, 0x7e98ac59d60787e7),
        ] {
            let (n, bytes) = format.geometry();
            let mut input: Vec<_> = (0..bytes).map(|i| (i * 73 + 29) as u8).collect();
            if matches!(format, Format::Q6_K) {
                input[bytes - 2..].copy_from_slice(&[0, 52]);
            } else {
                input[..2].copy_from_slice(&[0, 52]);
            }
            if matches!(format, Format::Q4_K | Format::Q5_K) {
                input[2..4].copy_from_slice(&[0, 56]);
            }
            let mut output = Vec::new();
            format.unpack(&input, &mut output);
            assert_eq!(output.len(), n);
            let fingerprint = output
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .fold(0xcbf29ce484222325u64, |h, byte| {
                    (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
            assert_eq!(fingerprint, expected);
        }
    }

    #[test]
    fn read_ranges_cross_experts_and_segments() -> Result<()> {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "te-packed-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        for v in [1f32, 2., 3., 4., 5., 6., 7., 8.] {
            file.write_all(&v.to_le_bytes())?;
        }
        let tensor = Tensor {
            shape: vec![2, 4],
            groups: 2,
            segments: vec![
                Segment {
                    file: 0,
                    offset: 0,
                    format: Format::F32,
                    elements: 2,
                },
                Segment {
                    file: 0,
                    offset: 16,
                    format: Format::F32,
                    elements: 2,
                },
            ],
        };
        assert!(tensor.validate(&[32]));
        assert!(!tensor.validate(&[30]));
        let mut bytes = 0;
        let actual = tensor.decode(&mut [file], 1, 6, &mut bytes)?;
        assert_eq!(actual, [2., 5., 6., 3., 4., 7.]);
        assert_eq!(bytes, 24);
        Ok(())
    }
}
