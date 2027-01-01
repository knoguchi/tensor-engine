//! Allocation identity follows the backing buffer, never the tensor shape.
use super::{Device, ResidentPipeline};
use crate::EvictionPolicy;
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, Weak},
};
use tensor_engine_core::{ErrorCode, TensorError};

/// One identity per allocation. Views report the identity of the root.
/// A separate lifetime token leaves Arc::get_mut on the buffer unaffected.
#[derive(Default, Debug)]
pub struct StorageIdentity(OnceLock<Arc<()>>);

/// Report the root allocation and its full logical byte length.
pub trait ResidentStorage {
    fn storage(&self) -> (&StorageIdentity, usize);
    /// Logical bytes available through this handle. Views must override this.
    fn logical_bytes(&self) -> usize {
        self.storage().1
    }
    fn is_view(&self) -> bool;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResidentMemory {
    pub budget: usize,
    /// Unique roots retained by callers or the cache.
    pub live_bytes: usize,
    /// Released roots still reserved until the next queue boundary.
    pub pending_bytes: usize,
    /// High water mark including per-operation workspace.
    pub peak_bytes: usize,
    pub allocations: usize,
    pub model_evictions: u64,
}

// Last use on the ordered device queue. A later reader moves a
// committed root back to Tail, including reads through sibling views.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LastUse {
    Complete,
    Prefix,
    Tail,
}

struct Root {
    token: Weak<()>,
    bytes: usize,
    last: LastUse,
}

pub(super) struct Ledger<B> {
    pub budget: usize,
    pub peak: usize,
    roots: BTreeMap<usize, Root>,
    storage: fn(&B) -> (&StorageIdentity, usize),
    view: fn(&B) -> bool,
}

impl<B> Ledger<B> {
    fn identity(&self, b: &B) -> (usize, Weak<()>, usize) {
        let (id, bytes) = (self.storage)(b);
        let token = id.0.get_or_init(|| Arc::new(()));
        (Arc::as_ptr(token) as usize, Arc::downgrade(token), bytes)
    }
    pub fn track(&mut self, b: &B, queued: bool) {
        let (key, token, bytes) = self.identity(b);
        let root = self.roots.entry(key).or_insert(Root {
            token,
            bytes,
            last: LastUse::Complete,
        });
        if queued {
            root.last = LastUse::Tail;
        }
    }
    // A later GPU write on this same ordered queue can inherit an
    // equal-sized reservation after the last reader. The allocator orders
    // reuse. Never transfer a live root or grant this credit to a host copy.
    pub fn reuse_output(&mut self, bytes: usize) {
        let released = self.roots.iter().find_map(|(&k, r)| {
            (r.last != LastUse::Complete && r.bytes == bytes && r.token.strong_count() == 0)
                .then_some(k)
        });
        if let Some(k) = released {
            self.roots.remove(&k);
        }
    }
    fn advance(&mut self, from: LastUse, to: LastUse) {
        for root in self.roots.values_mut().filter(|r| r.last == from) {
            root.last = to;
        }
    }

    pub fn collect(&mut self, finished: bool) {
        self.roots.retain(|_, r| {
            if finished {
                r.last = LastUse::Complete;
            }
            r.last != LastUse::Complete || r.token.strong_count() != 0
        });
    }
    fn snapshot(&self) -> ResidentMemory {
        let mut m = ResidentMemory {
            budget: self.budget,
            peak_bytes: self.peak,
            ..Default::default()
        };
        for r in self.roots.values() {
            if r.token.strong_count() != 0 {
                m.live_bytes += r.bytes;
            } else if r.last != LastUse::Complete {
                m.pending_bytes += r.bytes;
            } else {
                continue;
            }
            m.allocations += 1;
        }
        m
    }
    pub fn used(&self) -> usize {
        let m = self.snapshot();
        m.live_bytes + m.pending_bytes
    }
    pub fn is_view(&self, b: &B) -> bool {
        (self.view)(b)
    }
    pub fn cached<'a>(&self, buffers: impl Iterator<Item = &'a Arc<B>>) -> usize
    where
        B: 'a,
    {
        buffers
            .map(|b| {
                let (k, _, bytes) = self.identity(b);
                (k, bytes)
            })
            .collect::<BTreeMap<_, _>>()
            .values()
            .sum()
    }
}

impl<D: Device> ResidentPipeline<D> {
    /// Budget includes inputs registered at submission, retained results,
    /// cached weights and queued uses. No manual subtraction of live views.
    pub fn with_shared_budget(
        device: D,
        budget: usize,
        policy: EvictionPolicy,
        capacity: usize,
    ) -> Self
    where
        D::Buffer: ResidentStorage,
    {
        // ModelCache still chooses victims. Its logical sum can count
        // several slots for one root, so only the ledger sets the limit.
        let mut p = Self::new(device, usize::MAX, policy, capacity);
        p.device
            .set_resident_pool_limit(Self::pool_limit(budget, capacity));
        p.ledger = Some(Ledger {
            budget,
            peak: 0,
            roots: BTreeMap::new(),
            storage: D::Buffer::storage,
            view: D::Buffer::is_view,
        });
        p
    }
    pub fn memory(&self) -> Option<ResidentMemory> {
        let mut m = self.ledger.as_ref()?.snapshot();
        m.model_evictions = self.weights.evictions();
        Some(m)
    }
    pub(super) fn trim_to(&mut self, active: Option<u64>, limit: usize) {
        let ledger = self.ledger.as_mut().unwrap();
        while ledger.used() > limit {
            let deficit = ledger.used() - limit;
            if !self.weights.trim_idle(active, deficit) {
                break;
            }
            ledger.collect(false);
        }
    }
    // Reclaim the unavoidable live deficit first. Dropping a cache
    // handle cannot free a queued root before its last GPU reader.
    // Wait only if the pending reservations still block admission.
    pub(super) fn reserve(
        &mut self,
        active: Option<u64>,
        need: usize,
    ) -> Result<usize, TensorError> {
        let ledger = self.ledger.as_mut().unwrap();
        ledger.collect(false);
        let limit = ledger.budget.saturating_sub(need);
        if ledger.used() > limit && self.pending {
            let mut live = ledger.snapshot().live_bytes;
            while live > limit && self.weights.trim_idle(active, live - limit) {
                ledger.collect(false);
                live = ledger.snapshot().live_bytes;
            }
            if ledger.used() <= limit {
                // The upload fits alongside prior readers. Start them now
                // so a subsequent eviction can fence just this prefix.
                if self.device.commit_prefix() {
                    ledger.advance(LastUse::Tail, LastUse::Prefix);
                }
            } else {
                let reclaimable: usize = ledger
                    .roots
                    .values()
                    .filter(|r| r.last == LastUse::Prefix && r.token.strong_count() == 0)
                    .map(|r| r.bytes)
                    .sum();
                if ledger.used() - reclaimable <= limit {
                    self.device
                        .wait_prefix()
                        .inspect_err(|_| self.weights.clear())?;
                    ledger.advance(LastUse::Prefix, LastUse::Complete);
                    ledger.collect(false);
                } else {
                    self.finish()?;
                }
            }
        } else {
            self.trim_to(active, limit);
        }
        let ledger = self.ledger.as_mut().unwrap();
        let used = ledger.used();
        if used > ledger.budget {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "live allocations exceed the pipeline budget",
            ));
        }
        ledger.peak = ledger.peak.max(used);
        Ok(used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_wait_does_not_release_a_later_reader() {
        let mut ledger = Ledger {
            budget: 64,
            peak: 0,
            roots: BTreeMap::new(),
            storage: |id: &StorageIdentity| (id, 32),
            view: |_| false,
        };
        let a = StorageIdentity::default();
        let b = StorageIdentity::default();
        ledger.track(&a, true);
        ledger.track(&b, true);
        ledger.advance(LastUse::Tail, LastUse::Prefix);
        ledger.track(&b, true);
        drop((a, b));
        assert_eq!(ledger.snapshot().pending_bytes, 64);
        ledger.advance(LastUse::Prefix, LastUse::Complete);
        ledger.collect(false);
        assert_eq!(ledger.snapshot().pending_bytes, 32);
        ledger.collect(true);
        assert_eq!(ledger.snapshot().allocations, 0);
    }
}
