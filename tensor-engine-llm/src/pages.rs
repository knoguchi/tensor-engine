//! Sequence-local address tables and exclusive, transferable KV pages.
use super::*;
use cudarc::driver::DevicePtr;
use std::sync::Mutex;

/// Tokens per page, matching kv_row in granite.cu.
pub(in crate::granite) const PAGE_TOKENS: usize = 16;

/// Physical page counts across all sessions using one pool.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvPageStats {
    pub active: usize,
    pub free: usize,
    pub peak_active: usize,
    pub reused: usize,
    pub page_bytes: usize,
}

struct Pool {
    limit: usize,
    ordinal: usize,
    stats: KvPageStats,
    free: Vec<CudaSlice<f32>>,
}

/// A bounded, lazily allocated pool on one CUDA primary context.
/// Idle pages stay resident until trimmed or the last owner drops.
#[derive(Clone)]
pub struct KvPagePool(Arc<Mutex<Pool>>);

impl KvPagePool {
    pub(super) fn sequence(&self, stream: Arc<CudaStream>, limit: usize) -> Pages {
        Pages {
            pool: self.clone(),
            stream,
            limit,
            bytes: self.stats().page_bytes,
            owned: Vec::new(),
            retain_idle: true,
        }
    }

    pub fn stats(&self) -> KvPageStats {
        self.0.lock().unwrap().stats
    }
    /// Release only idle pages. Active sequences keep their addresses.
    pub fn trim(&self) {
        let mut pool = self.0.lock().unwrap();
        pool.free.clear();
        pool.stats.free = 0;
    }
}

fn page_bytes(model: &Model) -> usize {
    8 * PAGE_TOKENS
        * model.size("layers")
        * model.size("kv_heads")
        * (model.size("embedding") / model.size("heads"))
}

impl GraniteQ8 {
    /// Pool pages span all layers and both F32 K and V planes.
    pub fn kv_page_pool(
        &self,
        device: &Device,
        max_pages: usize,
    ) -> Result<KvPagePool, TensorError> {
        let bytes = page_bytes(&self.granite.model);
        if max_pages == 0 || max_pages.checked_mul(bytes).is_none() {
            return Err(exhausted());
        }
        Ok(KvPagePool(Arc::new(Mutex::new(Pool {
            limit: max_pages,
            ordinal: device.graph_stream().context().ordinal(),
            stats: KvPageStats {
                page_bytes: bytes,
                ..Default::default()
            },
            free: Vec::new(),
        }))))
    }
}

pub(super) struct Pages {
    pool: KvPagePool,
    stream: Arc<CudaStream>,
    limit: usize,
    bytes: usize,
    owned: Vec<CudaSlice<f32>>,
    pub(super) retain_idle: bool,
}

impl Pages {
    pub(super) fn bytes(&self) -> usize {
        self.owned.len() * self.bytes
    }

    pub(super) fn ensure(
        &mut self,
        tokens: usize,
        available: usize,
        state: &mut crate::granite::kv::Storage,
    ) -> Result<(), TensorError> {
        let target = tokens.div_ceil(PAGE_TOKENS);
        let entries = self.limit.div_ceil(PAGE_TOKENS);
        if tokens > self.limit || target > available.saturating_sub(entries * 8) / self.bytes {
            return Err(exhausted());
        }
        let start = self.owned.len();
        if target <= start {
            return Ok(());
        }

        let mut pool = self.pool.0.lock().unwrap();
        let count = target - start;
        if count > pool.limit - pool.stats.active {
            return Err(exhausted());
        }
        // Publish ownership only after all allocations and the table
        // update succeed. A failure leaves the committed prefix usable.
        let reuse = count.min(pool.free.len());
        let mut fresh = Vec::new();
        for _ in reuse..count {
            fresh.push(
                self.stream
                    .alloc_zeros::<f32>(self.bytes / 4)
                    .map_err(error)?,
            );
        }
        if state.data.is_none() {
            state.data = Some(self.stream.alloc_zeros(entries * 2).map_err(error)?);
            state.capacity = entries * PAGE_TOKENS;
        }
        let mut words = Vec::with_capacity(count * 2);
        for page in pool.free.iter().rev().take(reuse).chain(&fresh) {
            let pointer = page.device_ptr(&self.stream).0;
            words.extend([
                f32::from_bits(pointer as u32),
                f32::from_bits((pointer >> 32) as u32),
            ]);
        }
        // Only the new entries change. The table address stays valid for
        // captured decode graphs. All writes precede attention on this stream.
        let mut dst = state
            .data
            .as_mut()
            .unwrap()
            .slice_mut(start * 2..target * 2);
        self.stream
            .memcpy_htod(&words[..], &mut dst)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        for _ in 0..reuse {
            self.owned.push(pool.free.pop().unwrap());
        }
        self.owned.append(&mut fresh);
        pool.stats.reused += reuse;
        pool.stats.free = pool.free.len();
        pool.stats.active += count;
        pool.stats.peak_active = pool.stats.active.max(pool.stats.peak_active);
        Ok(())
    }

    /// The caller drained all streams after an unsuccessful iteration.
    /// Table entries past the prefix are overwritten before the next use.
    pub(super) fn rollback(&mut self, tokens: usize, state: &mut crate::granite::kv::Storage) {
        let keep = tokens.div_ceil(PAGE_TOKENS);
        if keep == 0 {
            *state = Default::default();
        }
        let removed = self.owned.len() - keep;
        self.owned.truncate(keep);
        self.pool.0.lock().unwrap().stats.active -= removed;
    }

    pub(super) fn release(&mut self) {
        if self.owned.is_empty() {
            return;
        }
        // The session invalidates its graph before pages can change hands.
        let complete = self.stream.synchronize().is_ok();
        let mut pool = self.pool.0.lock().unwrap();
        pool.stats.active -= self.owned.len();
        if complete && self.retain_idle {
            pool.free.append(&mut self.owned);
        } else {
            self.owned.clear();
        }
        pool.stats.free = pool.free.len();
    }
}
impl Drop for Pages {
    fn drop(&mut self) {
        self.release();
    }
}

impl Q8Session<'_> {
    /// Switch an empty session to a stable address table. Only the table
    /// is sized for max_tokens. Physical pages are acquired on demand.
    pub fn enable_paged_kv(
        &mut self,
        pool: &KvPagePool,
        max_tokens: usize,
    ) -> Result<(), TensorError> {
        let bytes = page_bytes(&self.decoder.model.model);
        let p = pool.0.lock().unwrap();
        if self.cache.tokens != 0
            || max_tokens == 0
            || max_tokens > i32::MAX as usize
            || bytes != p.stats.page_bytes
            || p.ordinal != self.decoder.stream.context().ordinal()
        {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "incompatible KV pool or nonempty sequence",
            ));
        }
        drop(p);
        self.reset();
        self.ops.paged = true;
        self.pages = Some(pool.sequence(self.decoder.stream.clone(), max_tokens));
        Ok(())
    }

    /// End the sequence and return to contiguous KV storage.
    pub fn disable_paged_kv(&mut self) {
        self.reset();
        self.pages = None;
        self.ops.paged = false;
    }

    /// Cancel at a step boundary, returning pages and retaining model weights.
    pub fn cancel(&mut self) {
        self.reset();
    }

    /// Device KV capacity including the address table, excluding idle pool pages.
    pub fn kv_bytes(&self) -> usize {
        self.decoder.kernels.kv.bytes() + self.pages.as_ref().map_or(0, Pages::bytes)
    }
    /// High water mark since reset including weights, KV growth and workspace.
    pub fn peak_bytes(&self) -> usize {
        self.peak
    }
}

#[test]
#[ignore = "requires a CUDA GPU"]
fn growth_is_transactional_and_recycles_the_same_address() {
    use crate::granite::kv::Kv;
    let (model, _) = Model::parse(include_str!("../tests/tiny.txt")).unwrap();
    let bytes = page_bytes(&model);
    let device = Device::new().unwrap();
    let stream = device.graph_stream();
    let kv = Kv::new(&model, stream.clone());
    let pool = KvPagePool(Arc::new(Mutex::new(Pool {
        limit: 2,
        ordinal: stream.context().ordinal(),
        stats: KvPageStats {
            page_bytes: bytes,
            ..Default::default()
        },
        free: Vec::new(),
    })));
    let new = || Pages {
        retain_idle: true,
        pool: pool.clone(),
        stream: stream.clone(),
        limit: 33,
        bytes,
        owned: Vec::new(),
    };
    let mut a = new();
    let mut b = new();
    let budget = 2 * bytes + 24;
    a.ensure(16, budget, &mut kv.state.borrow_mut()).unwrap();
    let table = || {
        kv.state
            .borrow()
            .data
            .as_ref()
            .unwrap()
            .device_ptr(stream)
            .0
    };
    let address = table();
    let other = Kv::new(&model, stream.clone());
    b.ensure(1, budget, &mut other.state.borrow_mut()).unwrap();
    let recycled = b.owned[0].device_ptr(stream).0;
    assert!(a.ensure(17, budget, &mut kv.state.borrow_mut()).is_err());
    assert_eq!(a.bytes(), bytes);
    drop(b);
    assert!(
        a.ensure(17, budget - 1, &mut kv.state.borrow_mut())
            .is_err()
    );
    assert_eq!(pool.stats().free, 1);
    a.ensure(17, budget, &mut kv.state.borrow_mut()).unwrap();
    assert_eq!(address, table());
    assert_eq!(a.owned[1].device_ptr(stream).0, recycled);
    assert!(
        a.ensure(34, usize::MAX, &mut kv.state.borrow_mut())
            .is_err()
    );
    pool.trim();
    assert_eq!(pool.stats().active, 2);
    drop(a);
    assert_eq!(pool.stats().free, 2);
}
