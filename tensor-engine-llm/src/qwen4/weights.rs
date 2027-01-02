//! Index safetensors headers once. Decode only requested contiguous rows.
use super::*;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}
use tensor_engine_runtime::{ReadCacheLease, ReadOutcome, SharedReadCache};

struct Tensor {
    file: usize,
    offset: u64,
    shape: Vec<usize>,
    dtype: String,
}
#[derive(Clone, Hash, PartialEq, Eq)]
enum Key {
    Range(String, usize, usize),
    Bank(Vec<String>),
    Transposed(String),
}
/// A byte budget for decoded immutable weights, shared by Qwen4 sessions.
#[derive(Clone)]
pub struct WeightReadCache(Arc<SharedReadCache<Key, Vec<f32>>>);

impl WeightReadCache {
    pub fn new(bytes: usize) -> Self {
        Self(Arc::new(SharedReadCache::new(bytes)))
    }

    pub fn usage(&self) -> tensor_engine_runtime::ReadCacheUsage {
        self.0.usage()
    }
}

pub struct Weights {
    pub ops: ops::Executor,
    files: Vec<File>,
    entries: HashMap<String, Tensor>,
    packed: HashMap<String, packed::Tensor>,
    cache: HashMap<Key, (u64, Arc<Vec<f32>>)>,
    coordinated: Option<Arc<ReadCacheLease<Key, Vec<f32>>>>,
    limit: usize,
    used: usize,
    clock: u64,
    pub combine: bool,
    pub bytes: u64,
    pub total: u64,
    pub peak: usize,
    pub storage: super::StorageStats,
    pub cancelled: Option<Arc<AtomicBool>>,
}
impl Weights {
    pub fn open(root: &Path, limit: usize) -> Result<Self> {
        if root.join("packed-checkpoint.json").is_file() {
            let (files, tensors, total) = packed::open(root)?;
            return Ok(Self::new(files, HashMap::new(), tensors, total, limit));
        }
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
        Ok(Self::new(files, entries, HashMap::new(), total, limit))
    }
    fn new(
        files: Vec<File>,
        entries: HashMap<String, Tensor>,
        packed: HashMap<String, packed::Tensor>,
        total: u64,
        limit: usize,
    ) -> Self {
        Self {
            ops: ops::Executor::default(),
            files,
            entries,
            packed,
            combine: std::env::var("TE_QWEN4_PROJECTIONS").as_deref() != Ok("0"),
            cache: HashMap::new(),
            coordinated: None,
            limit,
            used: 0,
            clock: 0,
            bytes: 0,
            total,
            peak: 0,
            storage: Default::default(),
            cancelled: None,
        }
    }
    pub fn coordinate(&mut self, root: std::path::PathBuf, pool: &WeightReadCache) {
        self.coordinated = Some(Arc::new(pool.0.register(root)));
    }

    fn capacity(&self) -> usize {
        self.coordinated
            .as_ref()
            .map_or(self.limit, |pool| pool.share())
    }

    pub fn peak_cache_bytes(&self) -> usize {
        self.coordinated
            .as_ref()
            .map_or(self.peak, |pool| pool.usage().peak_bytes)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.entries
            .get(name)
            .ok_or_else(|| format!("missing or unsupported tensor {name}").into())
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        if let Some(tensor) = self.packed.get(name) {
            return Ok(&tensor.shape);
        }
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
        self.check_cancelled()?;
        if let Some(tensor) = self.packed.get(name) {
            return tensor.integers(&mut self.files, &mut self.bytes);
        }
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
        self.total.saturating_mul(2) <= self.capacity() as u64
    }
    pub fn get(&mut self, name: &str) -> Result<Arc<Vec<f32>>> {
        self.range(name, 0, self.shape(name)?.iter().product())
    }
    pub fn range(&mut self, name: &str, start: usize, count: usize) -> Result<Arc<Vec<f32>>> {
        self.cached(Key::Range(name.to_owned(), start, count), count)
    }

    pub fn fits_bank(&self, count: usize) -> bool {
        count <= self.capacity() / 4
    }

    // Decode directly into a cacheable bank. Individual ranges never acquire
    // a second cache entry as a side effect of packing.
    pub fn bank(&mut self, names: Vec<String>, count: usize) -> Result<Arc<Vec<f32>>> {
        self.cached(Key::Bank(names), count)
    }
    // Checkpoint expert matrices are [E,N,K]. Grouped row products
    // use [E,K,N]. Charge the packed copy to the same bounded LRU.
    pub fn transposed_bank(&mut self, name: &str) -> Result<Arc<Vec<f32>>> {
        let len = self.shape(name)?.iter().product();
        self.cached(Key::Transposed(name.into()), len)
    }
    fn load(&mut self, key: &Key, count: usize) -> Result<Vec<f32>> {
        match key {
            Key::Range(name, start, n) => self.decode(name, *start, *n),
            Key::Transposed(name) => {
                let key = Key::Range(name.clone(), 0, count);
                let source = if let Some(pool) = &self.coordinated {
                    pool.ready(&key)
                } else {
                    self.cache.get(&key).map(|(_, data)| data.clone())
                };
                self.transpose(name, count, source)
            }
            Key::Bank(names) => {
                let mut data = Vec::with_capacity(count);
                for name in names {
                    let len = self.shape(name)?.iter().product();
                    data.extend(self.decode(name, 0, len)?);
                }
                Ok(data)
            }
        }
    }

    fn transpose(
        &mut self,
        name: &str,
        count: usize,
        source: Option<Arc<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let &[e, n, k] = self.shape(name)? else {
            return Err("expected rank-three bank".into());
        };
        let mut data = vec![0.; count];
        for i in 0..e {
            self.check_cancelled()?;
            let start = i * n * k;
            let decoded;
            let matrix = if let Some(bank) = &source {
                &bank[start..start + n * k]
            } else {
                decoded = self.decode(name, start, n * k)?;
                &decoded[..]
            };
            transpose_matrix(matrix, &mut data[start..start + n * k], n, k);
        }
        Ok(data)
    }

    fn read_miss(
        &mut self,
        key: &Key,
        count: usize,
        expert: bool,
        keep_source: bool,
    ) -> Result<Vec<f32>> {
        self.storage.cache_misses += 1;
        self.storage.expert_cache_misses += u64::from(expert);
        let mut before = self.bytes;
        let data = match key {
            Key::Transposed(name) if keep_source => {
                let source = self.get(name)?;
                // The nested range miss has already accounted for its reads.
                before = self.bytes;
                self.transpose(name, count, Some(source))
            }
            _ => self.load(key, count),
        };
        if expert {
            self.storage.expert_bytes += self.bytes - before;
        }
        data
    }

    pub fn check_cancelled(&self) -> Result<()> {
        if self
            .cancelled
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            Err(tensor_engine_core::TensorError::new(
                tensor_engine_core::ErrorCode::Cancelled,
                "Qwen4 inference cancelled",
            )
            .into())
        } else {
            Ok(())
        }
    }

    fn cached(&mut self, key: Key, count: usize) -> Result<Arc<Vec<f32>>> {
        self.check_cancelled()?;
        let expert = matches!(&key, Key::Range(name, ..) | Key::Transposed(name) if name.contains(".experts."));
        let size = count.checked_mul(4).ok_or("weight size overflow")?;
        if let Some(pool) = self.coordinated.clone() {
            let flag = self.cancelled.clone();
            let keep_source = size <= pool.share() / 2;
            let (data, outcome) = pool.get_or_load(
                &key,
                size,
                || {
                    flag.as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Acquire))
                },
                || self.read_miss(&key, count, expert, keep_source),
            )?;
            if matches!(outcome, ReadOutcome::Hit | ReadOutcome::Coalesced) {
                self.storage.cache_hits += 1;
                self.storage.expert_cache_hits += u64::from(expert);
                self.storage.coalesced_reads += u64::from(outcome == ReadOutcome::Coalesced);
            }
            return Ok(data);
        }
        self.clock += 1;
        if let Some((age, data)) = self.cache.get_mut(&key) {
            *age = self.clock;
            self.storage.cache_hits += 1;
            self.storage.expert_cache_hits += u64::from(expert);
            return Ok(data.clone());
        }
        // On a cold prefix, retain the original bank for subsequent decode
        // when both layouts fit. Reserve space for the transpose afterwards.
        if let Key::Transposed(name) = &key
            && size <= self.limit / 2
        {
            self.get(name)?;
        }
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
        let data = self.read_miss(&key, count, expert, false)?;
        self.check_cancelled()?;
        let data = Arc::new(data);
        if size <= self.limit {
            self.used += size;
            self.peak = self.peak.max(self.used);
            self.cache.insert(key, (self.clock, data.clone()));
        }
        Ok(data)
    }
    fn decode(&mut self, name: &str, start: usize, count: usize) -> Result<Vec<f32>> {
        self.check_cancelled()?;
        if let Some(tensor) = self.packed.get(name) {
            return tensor.decode(&mut self.files, start, count, &mut self.bytes);
        }
        Ok(match self.tensor(name)?.dtype.as_str() {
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
        })
    }
}

fn transpose_matrix(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    const TILE: usize = 32;
    for (block, input) in src.chunks(TILE.saturating_mul(cols)).enumerate() {
        let row = block * TILE;
        for (tile, output) in dst.chunks_mut(TILE.saturating_mul(rows)).enumerate() {
            let col = tile * TILE;
            let width = output.len() / rows;
            for (i, source) in input.chunks_exact(cols).enumerate() {
                for (j, &v) in source[col..col + width].iter().enumerate() {
                    output[j * rows + row + i] = v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_includes_partial_tiles() {
        let src: Vec<_> = (0..35 * 67).map(|i| i as f32).collect();
        let mut dst = vec![0.; src.len()];
        transpose_matrix(&src, &mut dst, 35, 67);
        for (i, v) in src.iter().enumerate() {
            assert_eq!(dst[(i % 67) * 35 + i / 67], *v);
        }
    }

    #[test]
    fn transposed_experts_preserve_order_and_reuse_decode_weights() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let name = "layers.0.mlp.experts.gate_up_proj";
        let mut w = Weights::open(&root, 1 << 20)?;
        let &[e, n, k] = w.shape(name)? else { panic!() };
        let packed = w.transposed_bank(name)?;
        let read = w.bytes;
        let original = w.get(name)?;
        assert_eq!(w.bytes, read);
        assert!(Arc::ptr_eq(&packed, &w.transposed_bank(name)?));
        for i in 0..e {
            for j in 0..n {
                for l in 0..k {
                    assert_eq!(packed[(i * k + l) * n + j], original[(i * n + j) * k + l]);
                }
            }
        }
        let mut bounded = Weights::open(&root, 4 * e * n * k)?;
        assert_eq!(bounded.transposed_bank(name)?, packed);
        assert_eq!(bounded.peak, 4 * e * n * k);
        Ok(())
    }
    #[test]
    fn ordered_bank_reuses_one_cache_entry() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/qwen4/tiny");
        let mut w = Weights::open(&root, 1 << 20)?;
        let names = ["a", "b"].map(|s| format!("layers.0.linear_attn.in_proj_{s}.weight"));
        let mut raw = Weights::open(&root, 0)?;
        let a = raw.get(&names[0])?;
        let b = raw.get(&names[1])?;
        let n = a.len() + b.len();
        assert!(!raw.fits_bank(n));
        let bank = w.bank(names.to_vec(), n)?;
        assert_eq!(*bank, [a.as_slice(), b.as_slice()].concat());
        let read = w.bytes;
        assert!(Arc::ptr_eq(&bank, &w.bank(names.to_vec(), n)?));
        assert_eq!((w.bytes, w.used, w.cache.len()), (read, 4 * n, 1));
        let reversed = w.bank(names.into_iter().rev().collect(), n)?;
        assert_eq!(*reversed, [b.as_slice(), a.as_slice()].concat());
        Ok(())
    }
}
