//! Divide one device budget among successive calls to different models.
use super::{CostModel, Device, DeviceCache, DeviceSession};
use std::{collections::VecDeque, sync::Arc};
use tensor_engine_core::TensorError;

/// How to reclaim idle models' immutable device inputs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EvictionPolicy {
    /// Evict the least recently used model first.
    #[default]
    Lru,
    /// A model whose cached inputs matched on its last call may skip
    /// eviction once. The next pass can evict it unless it was reused.
    SecondChance,
    /// Visit models in LRU order, dropping only the weights needed from
    /// the last victim. Use set_reload_costs to supply upload measurements.
    WeightCost,
    /// Evict weights used least often in the last four successful calls.
    /// Break ties by model recency and then the byte-based WeightCost rule.
    WeightFrequency,
}

struct Entry<B> {
    id: u64,
    cache: DeviceCache<B>,
    protected: bool,
    last: u64,
}

/// Shared budget for models taking turns on the same device. Model IDs
/// partition the caches. Content keys still identify the weights inside each
/// model. As with [DeviceSession::with_cache], use one pool per device.
pub struct ModelCache<B> {
    queue: VecDeque<Entry<B>>,
    policy: EvictionPolicy,
    budget: usize,
    bytes: usize,
    evictions: u64,
    clock: u64,
    costs: Option<Arc<CostModel>>,
}

impl<B> ModelCache<B> {
    pub fn new(budget: usize, policy: EvictionPolicy) -> Self {
        Self {
            queue: VecDeque::new(),
            policy,
            budget,
            bytes: 0,
            evictions: 0,
            clock: 0,
            costs: None,
        }
    }

    /// Set the upload times used by WeightCost. If any candidate size is
    /// unknown, compare byte counts for the entire candidate set.
    /// This does not change operation placement inside the session.
    pub fn set_reload_costs(&mut self, costs: Option<Arc<CostModel>>) {
        self.costs = costs;
    }

    /// Logical bytes of all idle models' retained inputs.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Models fully evicted for capacity. Partial trims and releases do not count.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub(crate) fn clear(&mut self) {
        self.queue.clear();
        self.bytes = 0;
    }

    fn take(&mut self, id: u64) -> Option<Entry<B>> {
        let i = self.queue.iter().position(|entry| entry.id == id)?;
        let entry = self.queue.remove(i)?;
        self.bytes -= entry.cache.bytes();
        Some(entry)
    }

    /// Release one model, including its eviction history.
    pub fn release(&mut self, id: u64) {
        self.take(id);
    }

    pub(crate) fn buffers(&self, id: Option<u64>) -> impl Iterator<Item = &Arc<B>> {
        self.queue
            .iter()
            .filter(move |e| id.is_none_or(|id| e.id == id))
            .flat_map(|e| e.cache.buffers())
    }
    pub(crate) fn retain_matching(
        &mut self,
        id: u64,
        keep: impl Fn(usize, [u8; 16], &tensor_engine_core::TensorDescriptor) -> bool,
    ) -> usize {
        let Some(e) = self.queue.iter_mut().find(|e| e.id == id) else {
            return 0;
        };
        let old = e.cache.bytes();
        e.cache.retain_matching(keep);
        self.bytes -= old - e.cache.bytes();
        let remaining = e.cache.bytes();
        if remaining == 0 {
            self.release(id);
        }
        remaining
    }
    // Preserve the active model while reclaiming idle weights. A trim
    // may release no root if another slot or caller still owns it.
    pub(crate) fn trim_idle(&mut self, active: Option<u64>, deficit: usize) -> bool {
        let saved = active.and_then(|id| self.take(id));
        let before = self.bytes;
        self.trim(before.saturating_sub(deficit));
        let trimmed = self.bytes < before;
        if let Some(e) = saved {
            self.bytes += e.cache.bytes();
            self.queue.push_back(e);
        }
        trimmed
    }

    fn trim(&mut self, limit: usize) {
        if self.policy == EvictionPolicy::WeightFrequency && self.bytes > limit {
            self.trim_frequency(limit);
            return;
        }
        while self.bytes > limit {
            let mut entry = self.queue.pop_front().expect("nonempty cache");
            let deficit = self.bytes - limit;
            if self.policy == EvictionPolicy::WeightCost && entry.cache.bytes() > deficit {
                let before = entry.cache.bytes();
                trim_weights(&mut entry.cache, deficit, self.costs.as_deref());
                self.bytes -= before - entry.cache.bytes();
                if entry.cache.bytes() > 0 {
                    self.queue.push_front(entry);
                    break;
                }
                self.evictions = self.evictions.saturating_add(1);
            } else if entry.protected {
                entry.protected = false;
                self.queue.push_back(entry);
            } else {
                self.bytes -= entry.cache.bytes();
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }

    fn trim_frequency(&mut self, limit: usize) {
        // Collect once, in LRU order within each frequency. Delay removing
        // empty models until the indices are no longer needed.
        let mut buckets: [Vec<_>; 5] = std::array::from_fn(|_| Vec::new());
        for (index, entry) in self.queue.iter().enumerate() {
            let age = self.clock.saturating_sub(entry.last).min(4);
            for (slot, bytes, recent) in entry.cache.slots() {
                if bytes > 0 {
                    let hits = ((recent << age) & 15).count_ones();
                    buckets[hits as usize].push((index, slot, bytes));
                }
            }
        }
        'outer: for mut bucket in buckets {
            for group in bucket.chunk_by_mut(|a, b| a.0 == b.0) {
                let need = self.bytes - limit;
                let cache = &mut self.queue[group[0].0].cache;
                // All fitting weights cost one byte per useful byte.
                // Prefer larger fits, then the smallest overshoot.
                group.sort_unstable_by_key(|&(_, slot, size)| {
                    (size.saturating_sub(need), std::cmp::Reverse(size), slot)
                });
                for &(_, slot, size) in group.iter() {
                    cache.discard(slot);
                    self.bytes -= size;
                    if self.bytes <= limit {
                        break 'outer;
                    }
                }
            }
        }
        let before = self.queue.len();
        self.queue.retain(|e| e.cache.bytes() > 0);
        self.evictions = self
            .evictions
            .saturating_add((before - self.queue.len()) as u64);
    }

    pub(crate) fn available(&self) -> usize {
        self.budget.saturating_sub(self.bytes)
    }

    /// Reclaim idle caches immediately when the budget decreases.
    pub fn set_budget(&mut self, budget: usize) {
        self.budget = budget;
        self.trim(budget);
    }

    /// Reserve up to `working_set` bytes for this model (including its own
    /// weights). Pass the supplied remaining budget to the session's execute
    /// method. A larger request gets the entire device budget, so ordinary
    /// placement may still spill or fall back to CPU. A failed call drops
    /// this model's cache. Other models keep their remaining entries.
    pub fn with_session<'d, D, R>(
        &mut self,
        device: &'d mut D,
        id: u64,
        working_set: usize,
        run: impl FnOnce(&mut DeviceSession<'d, D>, usize) -> Result<R, TensorError>,
    ) -> Result<R, TensorError>
    where
        D: Device<Buffer = B>,
    {
        let entry = self.take(id);
        let age = (self.policy == EvictionPolicy::WeightFrequency).then(|| {
            entry
                .as_ref()
                .map_or(0, |e| self.clock.saturating_sub(e.last).min(4) as u32 + 1)
        });
        let previous = entry.as_ref().map_or(self.clock, |e| e.last);
        let cache = entry.map(|e| e.cache).unwrap_or_default();
        self.trim(self.budget.saturating_sub(working_set));
        let available = self.budget - self.bytes;
        let mut session = DeviceSession::with_cache(device, cache);
        session.budget_limit = available;
        session.age = age;
        let result = run(&mut session, available)?;
        self.clock = self.clock.saturating_add(1);
        let last = if session.age == Some(0) {
            self.clock
        } else {
            previous
        };
        let protected = self.policy == EvictionPolicy::SecondChance
            && session.resources().matched_weight_bytes > 0;
        let cache = session.into_cache();
        if cache.bytes() != 0 && cache.bytes() <= available {
            self.bytes += cache.bytes();
            self.queue.push_back(Entry {
                id,
                cache,
                protected,
                last,
            });
        }
        Ok(result)
    }
}

// Rank once per partial trim. Cap useful bytes at the initial shortfall:
// a single huge weight should not win just because it overshoots the target.
// Cross multiplication avoids rounding the nanoseconds per useful byte.
fn trim_weights<B>(cache: &mut DeviceCache<B>, deficit: usize, costs: Option<&CostModel>) {
    let mut items: Vec<_> = cache
        .slots()
        .filter(|&(_, bytes, _)| bytes > 0)
        .map(|(slot, bytes, _)| (slot, bytes, costs.and_then(|c| c.upload_ns(bytes))))
        .collect();
    let calibrated = items.iter().all(|item| item.2.is_some());
    let price = |bytes: usize, ns: Option<u64>| {
        if calibrated {
            u128::from(ns.unwrap())
        } else {
            bytes as u128
        }
    };
    items.sort_unstable_by(|&(i, a, x), &(j, b, y)| {
        let left = price(a, x) * b.min(deficit) as u128;
        let right = price(b, y) * a.min(deficit) as u128;
        left.cmp(&right).then(b.cmp(&a)).then(i.cmp(&j))
    });
    let target = cache.bytes() - deficit;
    for (slot, _, _) in items {
        cache.discard(slot);
        if cache.bytes() <= target {
            break;
        }
    }
}
