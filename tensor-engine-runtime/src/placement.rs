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

pub(super) struct Placement<'a, B> {
    sizes: &'a [usize],
    budget: usize,
    used: usize,
    resident: BTreeMap<usize, Resident<B>>,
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
            resident: BTreeMap::new(),
            readers,
        }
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
        let held = hold(Space::Device, self.sizes[id.index()]);
        self.add(id, buffer, Some(held));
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
        debug_assert!(self.used <= self.budget);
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
        let mut room = self.budget.checked_sub(output)?.checked_sub(workspace)?;
        let mut other = self.used;
        for &owner in reads {
            let bytes = self.sizes[owner.index()];
            room = room.checked_sub(bytes)?;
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
