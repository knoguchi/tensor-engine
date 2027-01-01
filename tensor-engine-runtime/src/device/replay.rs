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

/// Single-entry cache for one device and a fixed fusion policy. Only
/// structural decisions survive a call. Placement, weight validity and
/// runtime buffer ownership are evaluated again on every execution.
#[derive(Default)]
pub struct PlanCache {
    mode: Option<Mode>,
    inputs: Vec<(TensorDescriptor, bool)>,
    tables: Option<PlanWith<()>>,
    hits: u64,
}

impl PlanCache {
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Discard structural decisions when the fusion provider changes.
    /// Keep lifetime counters for the model's trace.
    pub fn invalidate(&mut self) {
        self.mode = None;
        self.tables = None;
        self.inputs.clear();
    }

    pub(super) fn take(&mut self, mode: Mode, inputs: &[TensorBatch<'_>]) -> Option<PlanWith<()>> {
        if self.mode != Some(mode)
            || !self
                .inputs
                .iter()
                .map(|(d, c)| (d, *c))
                .eq(inputs.iter().map(|x| (&x.descriptor, x.is_constant)))
        {
            self.invalidate();
            return None;
        }
        let tables = self.tables.take()?;
        self.hits += 1;
        Some(tables)
    }

    pub(super) fn store(&mut self, mode: Mode, inputs: &[TensorBatch<'_>], tables: PlanWith<()>) {
        if self.mode != Some(mode) {
            self.inputs = inputs
                .iter()
                .map(|x| (x.descriptor.clone(), x.is_constant))
                .collect();
            self.mode = Some(mode);
        }
        self.tables = Some(tables);
    }
}
