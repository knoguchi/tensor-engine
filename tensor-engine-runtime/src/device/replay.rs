use crate::plan::PlanWith;
use tensor_engine_core::{TensorBatch, TensorDescriptor};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Mode {
    pub graph: u64,
    pub rows: usize,
    pub budget: usize,
    pub resident: bool,
    pub converts: bool,
    pub fused: bool,
}

/// Lifetime counters for structural planning. No device allocations or
/// execution results are retained in a plan.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Entries explicitly discarded, including changed graph definitions.
    pub invalidations: u64,
    pub entries: usize,
    /// Opt-in lookup and build time, excluding resolution and execution.
    pub planning_time: std::time::Duration,
}

type Signature = Vec<(TensorDescriptor, bool)>;

struct Entry {
    mode: Mode,
    inputs: Signature,
    tables: PlanWith<()>,
}

/// Bounded LRU for one device and a fixed fusion policy. Placement,
/// weight validity and buffer ownership are evaluated on each execution.
pub struct PlanCache {
    capacity: usize,
    entries: std::collections::VecDeque<Entry>,
    stats: PlanCacheStats,
    pub(super) timing: bool,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::with_capacity(4)
    }
}

impl PlanCache {
    /// Limit the total number of structural variants. Zero always rebuilds.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Default::default(),
            stats: Default::default(),
            timing: false,
        }
    }

    pub fn hits(&self) -> u64 {
        self.stats.hits
    }

    pub fn stats(&self) -> PlanCacheStats {
        PlanCacheStats {
            entries: self.entries.len(),
            ..self.stats
        }
    }

    pub fn set_timing(&mut self, enabled: bool) {
        self.timing = enabled;
    }

    pub(super) fn record_time(&mut self, start: std::time::Instant) {
        self.stats.planning_time += start.elapsed();
    }

    /// Discard all decisions when changing the fusion provider.
    pub fn invalidate(&mut self) {
        self.stats.invalidations += self.entries.len() as u64;
        self.entries.clear();
    }

    pub(super) fn forget(&mut self, graph: u64) {
        let before = self.entries.len();
        self.entries.retain(|e| e.mode.graph != graph);
        self.stats.invalidations += (before - self.entries.len()) as u64;
    }

    // Move the tables into the call. A hit carries its existing signature
    // back to store without cloning descriptors or rebuilding plan vectors.
    pub(super) fn take(
        &mut self,
        mode: Mode,
        inputs: &[TensorBatch<'_>],
        budget: usize,
    ) -> Option<(Signature, PlanWith<()>)> {
        let found = self.entries.iter().rposition(|e| {
            e.mode == mode
                && e.tables.fusion_budget.contains(&budget)
                && e.inputs
                    .iter()
                    .map(|(d, c)| (d, *c))
                    .eq(inputs.iter().map(|x| (&x.descriptor, x.is_constant)))
        });
        let Some(index) = found else {
            self.stats.misses += 1;
            return None;
        };
        let entry = self.entries.remove(index)?;
        self.stats.hits += 1;
        Some((entry.inputs, entry.tables))
    }

    pub(super) fn store(
        &mut self,
        mode: Mode,
        inputs: &[TensorBatch<'_>],
        signature: Option<Signature>,
        tables: PlanWith<()>,
    ) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
            self.stats.evictions += 1;
        }
        self.entries.push_back(Entry {
            mode,
            inputs: signature.unwrap_or_else(|| {
                inputs
                    .iter()
                    .map(|x| (x.descriptor.clone(), x.is_constant))
                    .collect()
            }),
            tables,
        });
    }
}
