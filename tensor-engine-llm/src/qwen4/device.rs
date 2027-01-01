//! A graph per operation shape, with separate cache slots for each projection,
//! packed expert and vocabulary tile. All slots share one device budget.
use super::Result;
use tensor_engine_core::{TensorBatch, TensorBatchOutput};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::{Device, EvictionPolicy, ModelCache};

#[derive(Default, Debug, Clone, Copy)]
pub struct DeviceStats {
    /// Calls that used device memory, including mixed CPU/device graphs.
    pub device_graphs: usize,
    /// Resident submissions that reused a cached execution plan.
    pub plan_hits: u64,
    /// Structural lookups requiring a fresh plan.
    pub plan_misses: u64,
    /// Graphs that reused resolved shapes independently of plan hits.
    pub resolution_hits: u64,
    /// GPU command reuse counters, separate from structural plan hits.
    pub regions: tensor_engine_runtime::RegionStats,
    /// High-water mark for the resident graph-buffer pool, excluding driver resources.
    pub peak_pool_bytes: Option<usize>,
    /// Ordered rank-one updates submitted as a single kernel per sequence chunk.
    pub scan_dispatches: u64,
    /// Grouped row products encoded on device, excluding direct row kernels.
    pub grouped_dispatches: u64,
    /// Original matrix products eliminated by resident plan selection.
    pub products_saved: usize,
    /// Submissions where the planner combined projections.
    pub combined_graphs: usize,
    pub uploaded_bytes: usize,
    pub downloaded_bytes: usize,
    pub matched_weight_bytes: usize,
    pub cached_bytes: usize,
    /// Live sequence state between submissions.
    pub resident_bytes: usize,
}

pub trait Backend {
    fn execute(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        slot: u64,
    ) -> Result<()>;
    fn stats(&self) -> DeviceStats;
}

struct Accelerator<D: Device> {
    pool: ModelCache<D::Buffer>,
    device: D,
    stats: DeviceStats,
}

pub fn accelerator<D: Device + 'static>(device: D, budget: usize) -> Box<dyn Backend> {
    Box::new(Accelerator {
        pool: ModelCache::new(budget, EvictionPolicy::SecondChance),
        device,
        stats: DeviceStats::default(),
    })
}

impl<D: Device> Backend for Accelerator<D> {
    fn stats(&self) -> DeviceStats {
        self.stats
    }
    fn execute(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        slot: u64,
    ) -> Result<()> {
        // Slot zero is for dynamic operands. Each other slot belongs to one
        // immutable checkpoint range (or one expert's gate/up and down pair).
        let keys: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, t)| {
                t.is_constant
                    .then(|| ((u128::from(slot) << 64) | i as u128).to_le_bytes())
            })
            .collect();
        let working_set = inputs
            .iter()
            .map(|t| t.data.byte_len())
            .chain(outputs.iter().map(|t| t.data.byte_len()))
            .sum::<usize>();
        let resources =
            self.pool
                .with_session(&mut self.device, slot, working_set, |session, budget| {
                    session.set_matmul_tiling(true);
                    session.execute(graph, inputs, &keys, outputs, budget)?;
                    Ok(session.resources())
                })?;
        self.stats.device_graphs += usize::from(resources.peak_bytes > 0);
        self.stats.uploaded_bytes += resources.uploaded_bytes;
        self.stats.downloaded_bytes += resources.downloaded_bytes;
        self.stats.matched_weight_bytes += resources.matched_weight_bytes;
        self.stats.cached_bytes = self.pool.bytes();
        Ok(())
    }
}
