//! Placement policy for immutable buffers. All IDs are storage owners, never views.
mod critical;
pub(super) use critical::Prices;
use critical::Timeline;
use std::collections::{BTreeMap, VecDeque};
use tensor_engine_core::TensorError;
use tensor_engine_core::memory::{Held, Space, hold};
use tensor_engine_ir::{Graph, Node, ValueId};

/// A topological order with the same per-operation placement as graph order.
pub(super) struct Schedule {
    pub order: Vec<ValueId>,
    /// None means CPU. Keep eligibility and workspace tied to the same query.
    pub workspace: Vec<Option<usize>>,
}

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
    /// Operations executed by the CPU or GPU in the serial graph plan.
    pub cpu_steps: usize,
    pub gpu_steps: usize,
    pub fused_steps: usize,
    pub tile_steps: usize,
    pub stream_steps: usize,
    /// Whether measured costs selected the placement or fusion policy.
    pub cost_placed: bool,
    /// Estimated makespan in ns (ordinary, selected) at fixed placements.
    /// None if the branch comparison was unavailable.
    pub branch_ns: Option<(u128, u128)>,
    /// K-tiled products actually executed using double buffering.
    pub k_pipelines: usize,
    /// Maximum active K products sharing this model at a scheduling decision.
    pub k_sessions: usize,
    /// High water mark including retained inputs, outputs and operation workspace.
    pub peak_bytes: usize,
    /// Logical device-to-host bytes queued ahead of CPU readers.
    pub prefetched_bytes: usize,
    /// Uploads issued one operation early, included in uploaded_bytes.
    pub prefetched_input_bytes: usize,
    /// Logical uploads during host execution, including tiled products.
    pub uploaded_bytes: usize,
    /// Logical downloads including spills and final host exports.
    pub downloaded_bytes: usize,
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
    pinned: Vec<bool>,
    sizes: &'a [usize],
    budget: usize,
    used: usize,
    pub stats: DeviceResources,
    pub(crate) query: Option<std::sync::Arc<crate::query::Signal>>,
    evicted: Vec<bool>,
    resident: BTreeMap<usize, Resident<B>>,
    /// Whether the buffers take memory, and are not only planned.
    is_real: bool,
    // Reader positions in reverse order. Outputs live through final export.
    readers: Vec<Vec<usize>>,
    // Indexed by execution position, just like the reader lists.
    consumers: Vec<bool>,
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
            pinned: Vec::new(),
            sizes: &plan.byte_len,
            budget,
            used: 0,
            stats: DeviceResources::default(),
            query: None,
            evicted: Vec::new(),
            resident: BTreeMap::new(),
            is_real: true,
            readers,
            consumers: Vec::new(),
        }
    }

    pub fn set_sizes(&mut self, sizes: &'a [usize]) {
        self.sizes = sizes;
    }
    pub fn pin(&mut self, id: ValueId) {
        self.pinned.resize(self.sizes.len(), false);
        self.pinned[id.index()] = true;
    }

    /// Copy only bookkeeping. Planning must never retain or move real buffers.
    pub fn snapshot(&self) -> Placement<'a, ()> {
        Placement {
            pinned: self.pinned.clone(),
            sizes: self.sizes,
            budget: self.budget,
            used: self.used,
            stats: self.stats,
            query: None,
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
            consumers: self.consumers.clone(),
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

    pub fn remaining(&self) -> usize {
        self.budget - self.used
    }

    pub fn account_workspace(&mut self, workspace: usize) {
        debug_assert!(workspace <= self.budget - self.used);
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.used + workspace);
        if let Some(query) = &self.query {
            query.resize(self.used + workspace);
            if workspace != 0 {
                query.resize(self.used);
            }
        }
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
        if let Some(query) = &self.query {
            query.resize(self.used);
        }
        Some(resident.buffer)
    }

    /// Schedule ready device work, then independent CPU work, then CPU work
    /// that must wait for a device result. The existing reader lists are the
    /// outgoing edges of the materialized DAG (including fused inputs).
    pub fn branch_order(
        &mut self,
        plan: &Plan<'_>,
        retained: impl Fn(ValueId) -> bool,
        prefetch: &mut [bool],
        consumers: &[bool],
        prices: Option<Prices>,
        classify: impl Fn(ValueId, &Node, &[ValueId]) -> Result<Option<usize>, TensorError>,
    ) -> Result<Option<Schedule>, TensorError> {
        let ir = plan.graph.graph();
        self.consumers = consumers.to_vec();
        let ids: Vec<_> = ir.nodes().map(|(id, _)| id).collect();
        let mut dependencies = vec![Vec::new(); ids.len()];
        let mut workspace = vec![None; ids.len()];
        let mut pending = vec![0usize; ids.len()];
        let mut waits = vec![false; ids.len()];
        let mut count = 0;
        let mut gpu_count = 0;
        for (i, &id) in ids.iter().enumerate() {
            if !ir.is_required(id) || plan.skip[i] {
                continue;
            }
            count += 1;
            let reads = plan.reads(id, ir.node(id));
            // An operation that cannot fit even after eviction runs on the
            // host, just as in ordinary execution.
            workspace[i] = classify(id, ir.node(id), &reads)?
                .filter(|&w| self.room(&reads, self.sizes[i], w).is_some());
            dependencies[i] = reads;
            gpu_count += usize::from(workspace[i].is_some());
            for &reader in &self.readers[i] {
                pending[reader] += 1;
                waits[reader] |= workspace[i].is_some();
            }
        }
        if gpu_count == 0 || gpu_count == count {
            return Ok(None);
        }
        // Mark crossings once per backing allocation. An immediate CPU
        // reader has no intervening work to hide a readback behind.
        let mut mark_crossings = |order: &[ValueId]| {
            if prefetch.is_empty() {
                return;
            }
            prefetch.fill(false);
            let mut next: Option<usize> = None;
            for &id in order.iter().rev() {
                let i = id.index();
                if !ir.is_required(id) || plan.skip[i] {
                    continue;
                }
                if next.is_some_and(|j| workspace[j].is_none() && dependencies[j].contains(&id)) {
                    prefetch[i] = false;
                }
                if workspace[i].is_none() {
                    for &owner in &dependencies[i] {
                        if workspace[owner.index()].is_some() {
                            prefetch[owner.index()] = true;
                        }
                    }
                }
                next = Some(i);
            }
        };
        mark_crossings(&ids);
        let pressure = !self.fits_all(workspace.iter().flatten().copied().max().unwrap_or(0));
        let priority = |i: usize| match (workspace[i], waits[i]) {
            (Some(_), _) => 0,
            (None, false) => 1,
            (None, true) => 2,
        };
        let mut ready: [VecDeque<usize>; 3] = Default::default();
        for (i, &id) in ids.iter().enumerate() {
            if ir.is_required(id) && !plan.skip[i] && pending[i] == 0 {
                ready[priority(i)].push_back(i);
            }
        }
        let build =
            |consume_first: bool, mut pending: Vec<usize>, mut ready: [VecDeque<usize>; 3]| {
                let mut order = Vec::with_capacity(count);
                while let Some(i) = ready.iter_mut().find_map(VecDeque::pop_front) {
                    order.push(ids[i]);
                    for &reader in self.readers[i].iter().rev() {
                        pending[reader] -= 1;
                        if pending[reader] == 0 {
                            let queue = &mut ready[priority(reader)];
                            if consume_first {
                                // Finish a branch before opening another live range.
                                queue.push_front(reader);
                            } else {
                                queue.push_back(reader);
                            }
                        }
                    }
                }
                order
            };
        let candidates = prices
            .as_ref()
            .map(|prices| prices.orders(self, plan, &ids, &dependencies, &workspace, &pending));
        let compact = pressure.then(|| build(true, pending.clone(), ready.clone()));
        let mut order = build(false, pending, ready);
        if order.len() != count {
            return Ok(None);
        }
        let estimate = |steps: &[ValueId], model: Option<&Prices>| {
            self.replay(
                plan,
                steps,
                &dependencies,
                &workspace,
                &retained,
                model,
                |_, _, _| {},
            )
        };
        let original = || {
            ids.iter()
                .copied()
                .filter(|&id| ir.is_required(id) && !plan.skip[id.index()])
                .collect::<Vec<_>>()
        };
        if let Some(compact) = compact {
            let original = original();
            if order == original && compact == original && candidates.is_none() {
                return Ok(None);
            }
            let baseline = estimate(&original, None);
            let mut best = baseline.score();
            let mut selected = None;
            for candidate in std::iter::once(&order).chain((compact != order).then_some(&compact)) {
                if candidate == &original {
                    continue;
                }
                let cost = estimate(candidate, None);
                if cost.no_worse_than(&baseline)
                    && (cost.score() < best || (selected.is_none() && cost.score() == best))
                {
                    best = cost.score();
                    selected = Some(candidate);
                }
            }
            order = match selected {
                None => original,
                Some(winner) if winner == &compact => compact,
                _ => order,
            };
        }
        if let Some(candidates) = candidates {
            let baseline = estimate(&order, prices.as_ref());
            let mut best = baseline.elapsed;
            let graph_order = original();
            let mut winner = &order;
            for (i, candidate) in candidates.iter().chain([&graph_order]).enumerate() {
                if *candidate == order || candidates[..i].contains(candidate) {
                    continue;
                }
                let cost = estimate(candidate, prices.as_ref());
                if cost.elapsed < best && cost.no_worse_than(&baseline) {
                    best = cost.elapsed;
                    winner = candidate;
                }
            }
            if best < baseline.elapsed {
                order = winner.clone();
            }
            self.stats.branch_ns = Some((baseline.elapsed, best));
        }
        if order.windows(2).all(|w| w[0].index() < w[1].index()) {
            return Ok(None);
        }
        mark_crossings(&order);
        self.reindex(&dependencies, &order);
        Ok(Some(Schedule { order, workspace }))
    }

    fn reindex(&mut self, dependencies: &[Vec<ValueId>], order: &[ValueId]) {
        // Rebuild last-reader positions in the new order. A view and its
        // source share an entry even when their uses change relative order.
        if !self.consumers.is_empty() {
            self.consumers = order.iter().map(|id| self.consumers[id.index()]).collect();
        }
        for uses in &mut self.readers {
            uses.clear();
        }
        for (position, &id) in order.iter().enumerate().rev() {
            for owner in &dependencies[id.index()] {
                self.readers[owner.index()].push(position);
            }
        }
    }

    /// Dry-run only metadata. The same reader positions and victims() policy
    /// are used by execution, including retained weights and host copies.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn replay(
        &self,
        plan: &Plan<'_>,
        order: &[ValueId],
        dependencies: &[Vec<ValueId>],
        workspace: &[Option<usize>],
        retained: &impl Fn(ValueId) -> bool,
        prices: Option<&Prices>,
        mut record: impl FnMut(usize, u128, u128),
    ) -> Traffic {
        let mut time = Timeline::default();
        let mut state = self.snapshot();
        state.reindex(dependencies, order);
        let ir = plan.graph.graph();
        let mut host: Vec<_> = ir
            .nodes()
            .map(|(_, node)| matches!(node, Node::Input { .. }))
            .collect();
        let mut up = 0u128;
        let mut down = 0u128;
        for (position, &id) in order.iter().enumerate() {
            let (before_up, before_down) = (up, down);
            let reads = &dependencies[id.index()];
            let i = id.index();
            if let Some(w) = workspace[i] {
                let victims = state
                    .victims(reads, self.sizes[i], w, |v| host[v.index()])
                    .expect("classification checked the operation working set");
                for v in victims {
                    let spill = if host[v.index()] {
                        0
                    } else {
                        self.sizes[v.index()]
                    };
                    if spill > 0
                        && let Some(p) = prices
                    {
                        time.copy(p.down[v.index()]);
                    }
                    down += spill as u128;
                    host[v.index()] = true;
                    state.evict(v, spill);
                }
                for &v in reads {
                    if state.get(v).is_none() {
                        if let Some(p) = prices {
                            time.copy(p.up[v.index()]);
                        }
                        up += self.sizes[v.index()] as u128;
                        state.insert(v, ());
                    }
                }
                if let Some(p) = prices {
                    time.device(p.ops[i].1);
                    if p.prefetch > 0
                        && let Some(&next) = order.get(position + 1)
                        && let Some(workspace) = workspace[next.index()]
                    {
                        let next = crate::device::inputs::Next {
                            reads: dependencies[next.index()].clone(),
                            output: self.sizes[next.index()],
                            workspace,
                        };
                        let mut free = state.remaining() - self.sizes[i] - w;
                        let mut staging = p.prefetch;
                        for &v in &next.reads {
                            let j = v.index();
                            let bytes = self.sizes[j];
                            if !matches!(ir.node(v), Node::Input { .. })
                                || state.get(v).is_some()
                                || bytes == 0
                                || bytes > staging
                            {
                                continue;
                            }
                            if bytes > free {
                                free += state.make_input_room(
                                    &next,
                                    bytes - free,
                                    id,
                                    reads,
                                    position,
                                    retained,
                                    |v| host[v.index()],
                                    plan,
                                );
                            }
                            if bytes <= free {
                                free -= bytes;
                                staging -= bytes;
                                up += bytes as u128;
                                time.host += u128::from(p.up[j]);
                                state.insert(v, ());
                            }
                        }
                    }
                }
                state.insert(id, ());
                state.account_workspace(w);
            } else {
                for &v in reads {
                    if !host[v.index()] {
                        if let Some(p) = prices {
                            time.copy(p.down[v.index()]);
                        }
                        down += self.sizes[v.index()] as u128;
                        host[v.index()] = true;
                    }
                }
                if let Some(p) = prices {
                    time.host += u128::from(p.ops[i].0);
                }
                host[i] = true;
            }
            record(position, up - before_up, down - before_down);
            for &v in reads {
                if state.consumed(v, position)
                    && plan.last_use[v.index()] != usize::MAX
                    && !retained(v)
                {
                    state.remove(v);
                }
            }
        }
        for output in ir.outputs() {
            let i = plan.storage[output.index()].index();
            if !host[i] {
                if let Some(p) = prices {
                    time.copy(p.down[i]);
                }
                down += self.sizes[i] as u128;
                host[i] = true;
            }
        }
        let kept = ir
            .inputs()
            .iter()
            .map(|&v| retained(v) && state.get(v).is_some())
            .collect();
        Traffic {
            elapsed: time.elapsed(),
            up,
            down,
            kept,
            stats: state.stats,
        }
    }

    /// True when this is the last operator reading this storage owner.
    pub fn consumed(&mut self, owner: ValueId, position: usize) -> bool {
        let uses = &mut self.readers[owner.index()];
        debug_assert_eq!(uses.last(), Some(&position));
        uses.pop();
        uses.is_empty()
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
            .filter(|id| {
                !reads.contains(id) && !self.pinned.get(id.index()).copied().unwrap_or(false)
            })
            .collect();
        candidates.sort_by_key(|&id| {
            let next = self.readers[id.index()]
                .last()
                .copied()
                .unwrap_or(usize::MAX);
            // A tile needed only by the host consumer must cross once
            // anyway. Export it before discarding a reusable device copy.
            let handoff = !self.consumers.is_empty()
                && !self.readers[id.index()].is_empty()
                && self.readers[id.index()].iter().all(|&p| self.consumers[p]);
            std::cmp::Reverse((handoff, has_host(id), next))
        });
        let mut victims = Vec::new();
        for id in candidates {
            victims.push(id);
            other -= self.sizes[id.index()];
            if other <= room {
                break;
            }
        }
        (other <= room).then_some(victims)
    }
}

pub(super) struct Traffic {
    elapsed: u128,
    pub(super) up: u128,
    pub(super) down: u128,
    kept: Vec<bool>,
    pub(super) stats: DeviceResources,
}

impl Traffic {
    fn score(&self) -> (u128, usize, usize) {
        (
            self.up + self.down,
            self.stats.evictions,
            self.stats.peak_bytes,
        )
    }

    fn no_worse_than(&self, baseline: &Self) -> bool {
        self.up <= baseline.up
            && self.down <= baseline.down
            && self.stats.evictions <= baseline.stats.evictions
            && self.stats.spill_bytes <= baseline.stats.spill_bytes
            && self.stats.reload_bytes <= baseline.stats.reload_bytes
            && baseline
                .kept
                .iter()
                .zip(&self.kept)
                .all(|(&old, &new)| !old || new)
    }
}
