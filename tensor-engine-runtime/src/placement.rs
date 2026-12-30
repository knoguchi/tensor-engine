//! Placement policy for immutable buffers. All IDs are storage owners, never views.
use std::collections::BTreeMap;
use tensor_engine_core::memory::{Held, Space, hold};
use tensor_engine_ir::{Graph, ValueId};

use super::Plan;

struct Resident<B> {
    id: ValueId,
    buffer: B,
    /// None for buffers that exist without this call.
    _held: Option<Held>,
}

/// Per-call logical device accounting. Excludes allocator pools, driver
/// overhead and buffers outside the runtime budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceResources {
    /// High water mark including retained inputs, outputs and operation workspace.
    pub peak_bytes: usize,
    /// Cached bytes matching required input slots, keys and descriptors at
    /// call entry. A later eviction can still force a new upload.
    pub matched_weight_bytes: usize,
    /// Number of copies discarded to make room, including clean copies.
    pub evictions: usize,
    /// Bytes downloaded to preserve a victim without a host copy.
    pub spill_bytes: usize,
    /// Bytes uploaded again after eviction in this call.
    pub reload_bytes: usize,
}

pub(super) struct Placement<'a, B> {
    sizes: &'a [usize],
    budget: usize,
    used: usize,
    pub stats: DeviceResources,
    evicted: Vec<bool>,
    resident: BTreeMap<usize, Resident<B>>,
    /// Whether the buffers take memory, and are not only planned.
    is_real: bool,
    // Reader positions in reverse order. Outputs live through final export.
    readers: Vec<Vec<usize>>,
}

impl<'a, B> Placement<'a, B> {
    pub fn new(ir: &Graph, plan: &'a Plan<'_>, budget: usize) -> Self {
        let mut readers = vec![Vec::new(); plan.storage.len()];
        for (id, node) in ir.nodes() {
            if ir.is_required(id) && !plan.skip[id.index()] {
                for owner in plan.reads(id, node) {
                    readers[owner.index()].push(id.index());
                }
            }
        }
        for uses in &mut readers {
            uses.reverse();
        }
        Self {
            sizes: &plan.byte_len,
            budget,
            used: 0,
            stats: DeviceResources::default(),
            evicted: Vec::new(),
            resident: BTreeMap::new(),
            is_real: true,
            readers,
        }
    }

    /// Copy only bookkeeping. Planning must never retain or move real buffers.
    pub fn snapshot(&self) -> Placement<'a, ()> {
        Placement {
            sizes: self.sizes,
            budget: self.budget,
            used: self.used,
            stats: self.stats,
            evicted: Vec::new(),
            resident: self
                .resident
                .iter()
                .map(|(&i, resident)| {
                    let planned = Resident {
                        id: resident.id,
                        buffer: (),
                        _held: None,
                    };
                    (i, planned)
                })
                .collect(),
            is_real: false,
            readers: self.readers.clone(),
        }
    }

    /// Remaining capacity after protecting every distinct input, the
    /// output, and the backend's workspace for one operation.
    pub fn room(&self, reads: &[ValueId], output: usize, workspace: usize) -> Option<usize> {
        reads.iter().try_fold(
            self.budget.checked_sub(output)?.checked_sub(workspace)?,
            |room, id| room.checked_sub(self.sizes[id.index()]),
        )
    }

    pub fn fits_all(&self, max_workspace: usize) -> bool {
        self.sizes
            .iter()
            .try_fold(max_workspace, |n, b| n.checked_add(*b))
            .is_some_and(|size| size <= self.budget)
    }

    pub fn get(&self, id: ValueId) -> Option<&B> {
        self.resident
            .get(&id.index())
            .map(|resident| &resident.buffer)
    }

    /// Whether `id` fits in addition to what is resident.
    pub fn has_room(&self, id: ValueId) -> bool {
        self.sizes[id.index()] <= self.budget.saturating_sub(self.used)
    }

    /// Adds a buffer that is working memory of this call.
    pub fn insert(&mut self, id: ValueId, buffer: B) {
        let bytes = self.sizes[id.index()];
        let held = self.is_real.then(|| hold(Space::Device, bytes));
        self.add(id, buffer, held);
    }

    /// Adds a buffer that stays on the device between calls.
    pub fn insert_kept(&mut self, id: ValueId, buffer: B) {
        self.add(id, buffer, None);
    }

    fn add(&mut self, id: ValueId, buffer: B, held: Option<Held>) {
        let resident = Resident {
            id,
            buffer,
            _held: held,
        };
        let previous = self.resident.insert(id.index(), resident);
        debug_assert!(previous.is_none());
        self.used += self.sizes[id.index()];
        self.account_workspace(0);
        if !self.evicted.is_empty() && std::mem::take(&mut self.evicted[id.index()]) {
            self.stats.reload_bytes += self.sizes[id.index()];
        }
    }

    pub fn account_workspace(&mut self, workspace: usize) {
        debug_assert!(workspace <= self.budget - self.used);
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.used + workspace);
    }

    pub fn evict(&mut self, id: ValueId, downloaded: usize) {
        self.remove(id);
        if self.evicted.is_empty() {
            self.evicted.resize(self.sizes.len(), false);
        }
        self.evicted[id.index()] = true;
        self.stats.evictions += 1;
        self.stats.spill_bytes += downloaded;
    }

    pub fn remove(&mut self, id: ValueId) -> Option<B> {
        let resident = self.resident.remove(&id.index())?;
        self.used -= self.sizes[id.index()];
        Some(resident.buffer)
    }

    pub fn consumed(&mut self, owner: ValueId, step: ValueId) {
        let uses = &mut self.readers[owner.index()];
        while uses.last() == Some(&step.index()) {
            uses.pop();
        }
    }

    /// None means that even an empty device could not run this operation.
    /// A rejected placement never changes residency or starts a transfer.
    pub fn victims(
        &self,
        reads: &[ValueId],
        output: usize,
        workspace: usize,
        has_host: impl Fn(ValueId) -> bool,
    ) -> Option<Vec<ValueId>> {
        let room = self.room(reads, output, workspace)?;
        let mut other = self.used;
        for &owner in reads {
            let bytes = self.sizes[owner.index()];

            if self.get(owner).is_some() {
                other -= bytes;
            }
        }
        if other <= room {
            return Some(Vec::new());
        }

        // Discard redundant copies before spilling live results. Within
        // each class prefer the buffer whose next use is farthest away.
        let mut candidates: Vec<_> = self
            .resident
            .values()
            .map(|resident| resident.id)
            .filter(|id| !reads.contains(id))
            .collect();
        candidates.sort_by_key(|&id| {
            let next = self.readers[id.index()]
                .last()
                .copied()
                .unwrap_or(usize::MAX);
            std::cmp::Reverse((has_host(id), next))
        });
        let mut victims = Vec::new();
        for id in candidates {
            victims.push(id);
            other -= self.sizes[id.index()];
            if other <= room {
                break;
            }
        }
        Some(victims)
    }
}
