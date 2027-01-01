//! Index safetensors headers once. Decode only requested contiguous rows.
use super::*;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    rc::Rc,
};

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}
struct Tensor {
    file: usize,
    offset: u64,
    shape: Vec<usize>,
    dtype: String,
}
type Key = (String, usize, usize);
pub struct Weights {
    pub ops: ops::Executor,
    files: Vec<File>,
    entries: HashMap<String, Tensor>,
    cache: HashMap<Key, (u64, Rc<Vec<f32>>)>,
    limit: usize,
    used: usize,
    clock: u64,
    pub bytes: u64,
    pub total: u64,
    pub peak: usize,
}
impl Weights {
    pub fn open(root: &Path, limit: usize) -> Result<Self> {
        #[derive(Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let index: Index = json(&root.join("model.safetensors.index.json"))?;
        let mut files = Vec::new();
        let mut entries = HashMap::new();
        let mut total = 0;
        for name in index
            .weight_map
            .values()
            .collect::<std::collections::BTreeSet<_>>()
        {
            if Path::new(name).file_name() != Some(name.as_ref()) {
                return Err("invalid shard filename".into());
            }
            let mut f = File::open(root.join(name))?;
            let len = f.metadata()?.len();
            total += len;
            let mut size = [0; 8];
            f.read_exact(&mut size)?;
            let size = u64::from_le_bytes(size);
            if size > 100_000_000 || size + 8 > len {
                return Err("bad safetensors header length".into());
            }
            let mut header = vec![0; size as usize];
            f.read_exact(&mut header)?;
            let map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
            for (key, value) in map {
                if index.weight_map.get(&key) != Some(name) {
                    continue;
                }
                let Entry {
                    dtype,
                    shape,
                    data_offsets: [start, end],
                } = serde_json::from_value(value)?;
                let bytes = match dtype.as_str() {
                    "BF16" => 2,
                    "F32" => 4,
                    "I64" => 8,
                    _ => continue,
                };
                let expected = shape
                    .iter()
                    .try_fold(bytes, |a: usize, b| a.checked_mul(*b))
                    .ok_or("shape overflow")?;
                if end > len - 8 - size
                    || end.checked_sub(start) != Some(expected as u64)
                    || shape.contains(&0)
                {
                    return Err(format!("bad tensor range for {key}").into());
                }
                let key = key
                    .strip_prefix("model.language_model.")
                    .unwrap_or(&key)
                    .to_owned();
                entries.insert(
                    key,
                    Tensor {
                        file: files.len(),
                        offset: 8 + size + start,
                        shape,
                        dtype,
                    },
                );
            }
            files.push(f);
        }
        Ok(Self {
            ops: ops::Executor::default(),
            files,
            entries,
            cache: HashMap::new(),
            limit,
            used: 0,
            clock: 0,
            bytes: 0,
            total,
            peak: 0,
        })
    }
    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.entries
            .get(name)
            .ok_or_else(|| format!("missing or unsupported tensor {name}").into())
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.tensor(name)?.shape)
    }
    fn read(&mut self, name: &str, start: usize, count: usize, width: usize) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        if start
            .checked_add(count)
            .is_none_or(|end| end > t.shape.iter().product())
        {
            return Err(format!("outside {name}").into());
        }
        let offset = t.offset + (start * width) as u64;
        let file = t.file;
        let mut raw = vec![0; count * width];
        self.files[file].seek(SeekFrom::Start(offset))?;
        self.files[file].read_exact(&mut raw)?;
        self.bytes += raw.len() as u64;
        Ok(raw)
    }
    pub fn multipliers(&mut self, name: &str) -> Result<Vec<i64>> {
        let t = self.tensor(name)?;
        if t.dtype != "I64" {
            return Err("expected int64 multipliers".into());
        }
        Ok(self
            .read(name, 0, t.shape.iter().product(), 8)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }
    pub fn fits_decoded(&self) -> bool {
        self.total.saturating_mul(2) <= self.limit as u64
    }
    pub fn get(&mut self, name: &str) -> Result<Rc<Vec<f32>>> {
        self.range(name, 0, self.shape(name)?.iter().product())
    }
    pub fn range(&mut self, name: &str, start: usize, count: usize) -> Result<Rc<Vec<f32>>> {
        self.clock += 1;
        let key = (name.to_owned(), start, count);
        if let Some((age, data)) = self.cache.get_mut(&key) {
            *age = self.clock;
            return Ok(data.clone());
        }
        let size = count.checked_mul(4).ok_or("weight size overflow")?;
        if size <= self.limit {
            while self.used > self.limit - size {
                let oldest = self
                    .cache
                    .iter()
                    .min_by_key(|(_, v)| v.0)
                    .unwrap()
                    .0
                    .clone();
                self.used -= 4 * self.cache.remove(&oldest).unwrap().1.len();
            }
        }
        let data: Vec<f32> = match self.tensor(name)?.dtype.as_str() {
            "BF16" => self
                .read(name, start, count, 2)?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                .collect(),
            "F32" => self
                .read(name, start, count, 4)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            _ => return Err(format!("expected BF16 or F32 for {name}").into()),
        };
        let data = Rc::new(data);
        if size <= self.limit {
            self.used += size;
            self.peak = self.peak.max(self.used);
            self.cache.insert(key, (self.clock, data.clone()));
        }
        Ok(data)
    }
}
