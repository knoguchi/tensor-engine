//! Sparse access to immutable banks. Source offsets are relative to one TileIo slot.
mod device;
pub use device::traffic::{BlockGenerator, TrafficCosts, TrafficPolicy, TrafficStats};
mod partition;
use crate::{Device, Pool, Scratch, TileIo};
pub use device::{DeviceWeightBlocks, ResidentWeights, WeightPipelineStats};
pub use partition::{PartitionBudget, PartitionStats, WeightPartition};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use tensor_engine_core::{
    BufferView, ErrorCode, TensorDescriptor, TensorError,
    memory::{Held, Space, hold},
};

/// A compact, aligned bank and the indices that address it. Keep these together.
/// Dropping this result releases staging independently of the source cache.
pub struct SelectedWeights<I = Vec<u32>> {
    /// Original descriptor with axis zero shortened to the distinct block count.
    pub descriptor: TensorDescriptor,
    /// Preserve the original index shape, order and duplicates when binding these.
    pub indices: I,
    /// Logical readback bytes including the count word for resident IDs.
    pub index_download_bytes: usize,
    /// Peak additional global device payload during compaction, including ranks.
    pub index_device_bytes: usize,
    /// Bytes requested from the source on this successful call.
    pub read_bytes: usize,
    /// Distinct blocks served from the cache.
    pub hits: usize,
    data: Scratch,
}

impl<I> SelectedWeights<I> {
    pub fn data(&self) -> BufferView<'_> {
        self.data.view()
    }
}

impl<I> std::fmt::Debug for SelectedWeights<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectedWeights")
            .field("descriptor", &self.descriptor)
            .field("read_bytes", &self.read_bytes)
            .field("hits", &self.hits)
            .finish_non_exhaustive()
    }
}

/// A bounded host cache for one immutable input of one source. Each complete
/// axis-zero slice is one block. Create a new instance when changing the source,
/// its contents or its layout. Pass host or device IDs.
pub struct WeightBlocks<S> {
    descriptor: TensorDescriptor,
    block: usize,
    held: Held,
    store: Store<S>,
}

// Only this state follows the reader thread. Memory counters stay local.
struct Store<S> {
    source: S,
    input: usize,
    block: usize,
    capacity: usize,
    cached: BTreeMap<u32, (u64, Box<[u8]>)>,
    lru: BTreeSet<(u64, u32)>,
    clock: u64,
}

impl<S: TileIo> WeightBlocks<S> {
    /// Cache budget is in payload bytes. A budget smaller than one block
    /// disables retention. Packed encodings must not span axis-zero slices.
    pub fn new(
        source: S,
        input: usize,
        descriptor: TensorDescriptor,
        cache_budget: usize,
    ) -> Result<Self, TensorError> {
        let total = descriptor.byte_size(1)?;
        if descriptor.shape.is_empty()
            || total == 0
            || (descriptor.block().0 > 1 && descriptor.rank() < 3)
        {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "expected nonempty, independently addressable blocks",
            ));
        }
        let block = total / descriptor.shape[0];
        Ok(Self {
            descriptor,
            block,
            held: hold(Space::Host, 0),
            store: Store {
                source,
                input,
                block,
                capacity: cache_budget / block,
                cached: BTreeMap::new(),
                lru: BTreeSet::new(),
                clock: 0,
            },
        })
    }

    pub fn cached_bytes(&self) -> usize {
        self.store.cached.len() * self.block
    }

    pub fn clear(&mut self) {
        self.store.cached.clear();
        self.store.lru.clear();
        self.store.clock = 0;
        self.held.resize(0);
    }

    fn check_cancel(&self) -> Result<(), TensorError> {
        self.store.check_cancel()
    }

    /// Read each distinct miss once in ascending ID order. Validate all IDs
    /// and the compact weight payload budget before any I/O. Cache hits are
    /// copied first so misses cannot evict blocks still needed by this call.
    /// On cancellation or error, discard staging and retain only complete
    /// blocks. A retry uses the same immutable source and cache.
    pub fn select(
        &mut self,
        ids: &[u32],
        staging_budget: usize,
    ) -> Result<SelectedWeights, TensorError> {
        self.check_cancel()?;
        if ids.is_empty() {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "empty weight selection",
            ));
        }
        let mut ranks = BTreeMap::new();
        for &id in ids {
            if id as usize >= self.descriptor.shape[0] {
                return Err(TensorError::new(
                    ErrorCode::IndexOutOfRange,
                    "weight block outside bank",
                ));
            }
            ranks.insert(id, 0u32);
            if ranks.len() > staging_budget / self.block {
                return Err(TensorError::new(
                    ErrorCode::ResourceExhausted,
                    "selected weights exceed staging budget",
                ));
            }
        }
        for (rank, slot) in ranks.values_mut().enumerate() {
            *slot = rank as u32;
        }
        let indices = ids.iter().map(|id| ranks[id]).collect();
        self.load(ranks.into_keys(), indices, 0)
    }

    /// Select weights for a dense resident UInt32 buffer of exactly `count`
    /// IDs. Bind the returned ranks as a resident input with the original ID
    /// shape. Only a count and the sorted unique IDs cross to the host.
    /// `staging_budget` limits host weight payload as in [Self::select].
    /// `workspace_budget` caps additional device bytes for ranks and scratch.
    /// The original input and subsequent graph have separate budgets.
    pub fn select_resident<D: Device>(
        &mut self,
        device: &mut D,
        ids: &D::Buffer,
        count: usize,
        staging_budget: usize,
        workspace_budget: usize,
    ) -> Result<SelectedWeights<Arc<D::Buffer>>, TensorError> {
        let (unique, ranks, bytes) = self.compact(device, ids, count, workspace_budget)?;
        if unique.len() > staging_budget / self.block {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "selected weights exceed staging budget",
            ));
        }
        self.load(unique.into_iter(), Arc::new(ranks), bytes)
    }

    fn compact<D: Device>(
        &self,
        device: &mut D,
        ids: &D::Buffer,
        count: usize,
        workspace_budget: usize,
    ) -> Result<(Vec<u32>, D::Buffer, usize), TensorError> {
        self.check_cancel()?;
        let blocks = self.descriptor.shape[0];
        if count == 0 || u32::try_from(count).is_err() || u32::try_from(blocks).is_err() {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                "invalid resident index dimensions",
            ));
        }
        let bytes = count
            .checked_add(count.min(blocks))
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= workspace_budget)
            .ok_or_else(|| {
                TensorError::new(
                    ErrorCode::ResourceExhausted,
                    "resident index workspace exceeds budget",
                )
            })?;
        device.flush_region()?;
        let (unique, ranks) = device.compact_indices(ids, count, blocks)?;
        self.check_cancel()?;
        if unique.is_empty()
            || unique.len() > count
            || unique.windows(2).any(|pair| pair[0] >= pair[1])
            || unique[unique.len() - 1] as usize >= blocks
        {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "invalid compact index list",
            ));
        }
        Ok((unique, ranks, bytes))
    }

    // Both paths share exactly the same cache ordering and read transaction.
    fn load<I>(
        &mut self,
        ids: impl ExactSizeIterator<Item = u32>,
        indices: I,
        index_device_bytes: usize,
    ) -> Result<SelectedWeights<I>, TensorError> {
        let count = ids.len();
        let mut descriptor = self.descriptor.clone();
        descriptor.shape[0] = count;
        let (data, hits) = self.store.stage(ids, &mut self.held)?;
        let read_bytes = (count - hits) * self.block;
        Ok(SelectedWeights {
            descriptor,
            indices,
            index_device_bytes,
            index_download_bytes: if index_device_bytes == 0 {
                0
            } else {
                4 * (count + 1)
            },
            read_bytes,
            hits,
            data,
        })
    }
}

impl<S: TileIo> Store<S> {
    fn check_cancel(&self) -> Result<(), TensorError> {
        if self.source.cancelled() {
            return Err(TensorError::new(
                ErrorCode::Cancelled,
                "weight selection cancelled",
            ));
        }
        Ok(())
    }

    fn retain(&mut self, held: &mut Held, id: u32, bytes: &[u8]) -> Result<(), TensorError> {
        if self.capacity == 0 {
            return Ok(());
        }
        // Reuse the victim allocation so insertion never needs a spare cache slot.
        let mut data = if self.cached.len() == self.capacity {
            let (_, victim) = self.lru.pop_first().unwrap();
            self.cached.remove(&victim).unwrap().1
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(self.block)
                .map_err(|e| TensorError::new(ErrorCode::ResourceExhausted, e.to_string()))?;
            v.resize(self.block, 0);
            v.into_boxed_slice()
        };
        data.copy_from_slice(bytes);
        self.clock += 1;
        self.cached.insert(id, (self.clock, data));
        self.lru.insert((self.clock, id));
        held.resize(self.cached.len() * self.block);
        Ok(())
    }

    fn stage(
        &mut self,
        ids: impl ExactSizeIterator<Item = u32>,
        held: &mut Held,
    ) -> Result<(Scratch, usize), TensorError> {
        let count = ids.len();
        let block = self.block;
        let size = block * count;
        let mut hits = 0;
        let data = Scratch::download(&mut Pool::default(), size, |dst| {
            let mut misses: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
            for (rank, (id, slot)) in ids.zip(dst.chunks_exact_mut(block)).enumerate() {
                self.check_cancel()?;
                if let Some((age, data)) = self.cached.get_mut(&id) {
                    slot.copy_from_slice(data);
                    self.lru.remove(&(*age, id));
                    self.clock += 1;
                    *age = self.clock;
                    self.lru.insert((*age, id));
                    hits += 1;
                } else {
                    let start = rank * block;
                    // Sorted distinct IDs make consecutive file blocks consecutive
                    // in the compact destination too. Never read across a gap.
                    let offset = id as usize * block;
                    if let Some((base, span)) = misses.last_mut()
                        && *base + span.len() == offset
                    {
                        span.end += block;
                    } else {
                        misses.push((offset, start..start + block));
                    }
                }
            }
            for (offset, span) in misses {
                self.check_cancel()?;
                let run = &mut dst[span];
                self.source.read(self.input, offset, run)?;
                // A failed range read publishes none of its bytes.
                for (i, slot) in run.chunks_exact(block).enumerate() {
                    self.retain(held, (offset / block + i) as u32, slot)?;
                }
            }
            self.check_cancel()
        })?;
        Ok((data, hits))
    }
}

/// Positional reader for one immutable, dense tensor inside a file.
/// Offsets are relative to the beginning of the tensor, not the file.
#[cfg(unix)]
pub struct WeightFile {
    file: std::fs::File,
    offset: u64,
}

#[cfg(unix)]
impl WeightFile {
    pub fn new(file: std::fs::File, offset: u64) -> Self {
        Self { file, offset }
    }
}

#[cfg(unix)]
impl TileIo for WeightFile {
    fn read(&mut self, _: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        use std::os::unix::fs::FileExt;
        let start = self
            .offset
            .checked_add(offset as u64)
            .filter(|start| start.checked_add(dst.len() as u64).is_some())
            .ok_or_else(|| {
                TensorError::new(ErrorCode::SizeOverflow, "weight file offset overflow")
            })?;
        self.file.read_exact_at(dst, start).map_err(|e| {
            TensorError::new(
                ErrorCode::InvalidBuffer,
                format!("weight file at {start}: {e}"),
            )
        })
    }
    fn write(&mut self, _: usize, _: usize, _: &[u8]) -> Result<(), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            "read-only weight file",
        ))
    }
}
