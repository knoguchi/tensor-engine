//! Divide one device budget among successive calls to different models.
use super::{Device, DeviceCache, DeviceSession};
use std::collections::VecDeque;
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
}

struct Entry<B> {
    id: u64,
    cache: DeviceCache<B>,
    protected: bool,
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
}

impl<B> ModelCache<B> {
    pub fn new(budget: usize, policy: EvictionPolicy) -> Self {
        Self {
            queue: VecDeque::new(),
            policy,
            budget,
            bytes: 0,
            evictions: 0,
        }
    }

    /// Logical bytes of all idle models' retained inputs.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Cumulative whole-model evictions due to capacity, excluding releases.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    fn take(&mut self, id: u64) -> Option<DeviceCache<B>> {
        let i = self.queue.iter().position(|entry| entry.id == id)?;
        let entry = self.queue.remove(i)?;
        self.bytes -= entry.cache.bytes();
        Some(entry.cache)
    }

    /// Release one model, including its eviction history.
    pub fn release(&mut self, id: u64) {
        self.take(id);
    }

    fn trim(&mut self, limit: usize) {
        while self.bytes > limit {
            let mut entry = self.queue.pop_front().expect("nonempty cache");
            if entry.protected {
                entry.protected = false;
                self.queue.push_back(entry);
            } else {
                self.bytes -= entry.cache.bytes();
                self.evictions = self.evictions.saturating_add(1);
            }
        }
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
        let cache = self.take(id).unwrap_or_default();
        self.trim(self.budget.saturating_sub(working_set));
        let available = self.budget - self.bytes;
        let mut session = DeviceSession::with_cache(device, cache);
        session.budget_limit = available;
        let result = run(&mut session, available)?;
        let protected = self.policy == EvictionPolicy::SecondChance
            && session.resources().matched_weight_bytes > 0;
        let cache = session.into_cache();
        if cache.bytes() != 0 && cache.bytes() <= available {
            self.bytes += cache.bytes();
            self.queue.push_back(Entry {
                id,
                cache,
                protected,
            });
        }
        Ok(result)
    }
}
