//! Reusable dispatch metadata. No entry owns a tensor or a Metal encoder.
use super::{Device, MTLSize, Pipeline};
use objc2_metal::MTLComputePipelineState;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// Cumulative counts for the current device.
#[derive(Default, Clone, Copy, Debug)]
pub struct BindingStats {
    /// Prepared dispatch plans.
    pub builds: u64,
    /// Submissions that reused a plan.
    pub hits: u64,
    /// Idle output allocations reassigned to the same plan.
    pub slot_hits: u64,
}

pub(super) struct Cache {
    pub enabled: bool,
    trace: bool,
    // Direct mapped and bounded even for unbounded dynamic graph inputs.
    // Index collisions only replace a plan. The entire launch ABI is checked.
    dense: Vec<Option<(u64, Dispatch<6>)>>,
    builds: Cell<u64>,
    hits: Cell<u64>,
}
impl Cache {
    pub fn new() -> Self {
        let flag = |name| std::env::var_os(name).as_deref() == Some("1".as_ref());
        Self {
            enabled: flag("TE_METAL_BINDINGS"),
            dense: Vec::new(),
            trace: flag("TE_METAL_BINDING_TRACE"),
            builds: Cell::new(0),
            hits: Cell::new(0),
        }
    }
    pub fn build(&self) -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        self.builds.set(self.builds.get() + 1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    pub fn dense(
        &mut self,
        pipeline: &Pipeline,
        index: usize,
        args: [u32; 6],
        count: usize,
    ) -> (u64, Dispatch<6>) {
        let i = index % 256;
        if self.dense.len() <= i {
            self.dense.resize(i + 1, None);
        }
        if let Some(pair) = self.dense[i]
            && pair.1.args == args
            && pair.1.grid.width == count
        {
            self.hit();
            return pair;
        }
        let pair = (self.build(), Dispatch::new(pipeline, args, [count, 1, 1]));
        self.dense[i] = Some(pair);
        pair
    }
    pub fn hit(&self) {
        self.hits.set(self.hits.get() + 1);
    }
}
impl Device {
    /// Number of fused reduction consumer programs submitted for execution.
    pub fn reduction_dispatches(&self) -> u64 {
        self.reduction_dispatches.get()
    }

    /// Reuse dispatch geometry, scalar arguments and idle physical slots.
    pub fn with_persistent_bindings(mut self) -> Self {
        self.bindings.enabled = true;
        self
    }
    /// Whether this device caches dispatch bindings between submissions.
    pub fn persistent_bindings_enabled(&self) -> bool {
        self.bindings.enabled
    }

    /// Inspect physical slot reuse independently of structural plan hits.
    pub fn binding_stats(&self) -> BindingStats {
        BindingStats {
            builds: self.bindings.builds.get(),
            hits: self.bindings.hits.get(),
            slot_hits: self.pool.slot_hits(),
        }
    }
    #[doc(hidden)]
    pub fn trace_bindings(&self, model: u64) {
        if self.bindings.trace {
            let p = self.pool.stats_physical();
            let s = self.binding_stats();
            eprintln!(
                "metal_bindings,model={model},allocations={},peak_bytes={},builds={},hits={},slot_hits={},dispatches={},mps_products={},reduction_dispatches={}",
                p.allocations,
                p.peak_reserved_bytes,
                s.builds,
                s.hits,
                s.slot_hits,
                self.dispatch_count(),
                self.mps_product_count(),
                self.reduction_dispatches()
            );
        }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        self.trace_bindings(u64::MAX);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Dispatch<const N: usize> {
    pub args: [u32; N],
    pub grid: MTLSize,
    pub group: MTLSize,
}
impl<const N: usize> Dispatch<N> {
    pub fn new(pipeline: &Pipeline, args: [u32; N], [width, height, depth]: [usize; 3]) -> Self {
        let most = pipeline.maxTotalThreadsPerThreadgroup();
        let x = most.min(width.min(256)).max(1);
        Self {
            args,
            grid: MTLSize {
                width,
                height,
                depth,
            },
            group: MTLSize {
                width: x,
                height: (most / x).min(height).max(1),
                depth: 1,
            },
        }
    }
}
