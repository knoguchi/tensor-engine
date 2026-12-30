//! Placement of recorded operations by minimum s-t cut.
use crate::{Device, DeviceOp, Operand, Plan, placement::Placement};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tensor_engine_core::{DType, TensorBatch};
use tensor_engine_ir::{BinaryOp, Cardinality, Node, ResolvedGraph, UnaryOp, ValueId};

/// Calibrated contiguous Float32 operations. All dimensions are per row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Operation {
    Add,
    Mul,
    Exp,
    Sum,
    Softmax,
    MatMul,
}

/// Tiled product identity for mixed-session calibration. Fields are
/// (M,K,N), available device bytes and pipeline mode.
pub type MatmulWorkload = ((usize, usize, usize), usize, bool);
type SharingKey = MatmulWorkload;

/// Machine-specific median wall costs in nanoseconds. Keep one table per
/// device pair and memory type. Unmeasured graphs use ordinary placement.
#[derive(Default)]
pub struct CostModel {
    active_tiles: AtomicUsize,
    active_mix: Mutex<Vec<SharingKey>>,
    mixed: BTreeMap<Vec<SharingKey>, Mix>,
    contended: BTreeMap<SharingKey, BTreeMap<usize, Contended>>,
    regions: BTreeMap<usize, Vec<Regions>>,
    pub(super) worker_start_ns: u64,
    pub(super) packing: BTreeMap<(usize, usize), u64>,
    pub(super) worker_blocks: BTreeMap<(usize, usize, usize), u64>,
    pub(super) joined: BTreeMap<SharingKey, BTreeMap<usize, u64>>,
    pub(super) sharing: BTreeMap<SharingKey, MatmulSharing>,
    fusions: BTreeMap<usize, Vec<Sample>>,
    ops: BTreeMap<(Operation, usize, usize, usize), (u64, u64)>,
    uploads: BTreeMap<usize, u64>,
    downloads: BTreeMap<usize, u64>,
}

#[derive(Default)]
pub(super) struct Contended {
    pub gpu: Option<u64>,
    pub splits: BTreeMap<usize, u64>,
}

#[derive(Default)]
struct Mix {
    gpu: Option<MixCost>,
    candidates: BTreeMap<Vec<usize>, MixCost>,
    choices: BTreeMap<SharingKey, Contended>,
}

struct MixCost {
    batch: u64,
    // Per workload, independent of the order of identical sessions.
    latency: BTreeMap<SharingKey, (u64, u64)>,
}

impl MixCost {
    fn adjusted(&self, control: &Self) -> Option<u64> {
        if self.latency.len() != control.latency.len() {
            return None;
        }
        let mut cost = u128::from(self.batch);
        for (job, &(tail, slowest)) in &self.latency {
            let &(p95, mean) = control.latency.get(job)?;
            // Penalize only the worst relative slowdown. A long call can
            // affect both metrics and should not be charged twice.
            for (value, baseline) in [(tail, p95), (slowest, mean)] {
                cost = cost.max(
                    (u128::from(self.batch) * u128::from(value)).div_ceil(u128::from(baseline)),
                );
            }
        }
        Some(u64::try_from(cost).unwrap_or(u64::MAX))
    }
}

// Keep the registration alive through both branches, including error paths.
pub(super) enum InFlight<'a> {
    Count(&'a AtomicUsize),
    Mixed(&'a Mutex<Vec<SharingKey>>, SharingKey),
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        match self {
            Self::Count(count) => {
                count.fetch_sub(1, Ordering::Relaxed);
            }
            Self::Mixed(active, key) => {
                let mut active = active.lock().unwrap();
                let i = active.binary_search(key).unwrap();
                active.remove(i);
            }
        }
    }
}

impl CostModel {
    /// Register a joint split for a group of concurrent products. Include
    /// one entry per session, paired with its CPU row count. Repeated
    /// workloads must use the same split. Supply elapsed batch ns divided
    /// by calls per session for each independent warm run. Register an
    /// all-GPU control and at least one alternative per group.
    pub fn matmul_mixed_trials(&mut self, jobs: &[(MatmulWorkload, usize)], trials: &[u64]) {
        self.register_mix(jobs, trials, BTreeMap::new());
    }

    /// Like matmul_mixed_trials, with one slice of warm call latencies
    /// (ns) per session in jobs order. Use equal positive sample counts.
    /// Supply latency data for the GPU control and every candidate.
    pub fn matmul_fair_trials(
        &mut self,
        jobs: &[(MatmulWorkload, usize)],
        trials: &[u64],
        calls: &[&[u64]],
    ) {
        if calls.len() != jobs.len() || calls.is_empty() {
            return;
        }
        let mut pooled = BTreeMap::<SharingKey, (Vec<u64>, u64)>::new();
        for (&(key, _), &times) in jobs.iter().zip(calls) {
            if times.is_empty() || times.len() != calls[0].len() || times.contains(&0) {
                return;
            }
            let mean = times
                .iter()
                .map(|&v| u128::from(v))
                .sum::<u128>()
                .div_ceil(times.len() as u128) as u64;
            let (samples, worst) = pooled.entry(key).or_default();
            samples.extend_from_slice(times);
            *worst = (*worst).max(mean);
        }
        let latency = pooled
            .into_iter()
            .map(|(k, (mut samples, worst))| {
                // Nearest rank p95 is ceil(19*n/20), without a large product.
                let index = samples.len() - samples.len() / 20 - 1;
                let (_, tail, _) = samples.select_nth_unstable(index);
                (k, (*tail, worst))
            })
            .collect();
        self.register_mix(jobs, trials, latency);
    }

    fn register_mix(
        &mut self,
        jobs: &[(MatmulWorkload, usize)],
        trials: &[u64],
        latency: BTreeMap<SharingKey, (u64, u64)>,
    ) {
        if jobs.len() < 2
            || trials.is_empty()
            || trials.contains(&0)
            || jobs
                .iter()
                .any(|&(((m, k, n), _, _), rows)| rows >= m || k == 0 || n == 0)
        {
            return;
        }
        let mut jobs = jobs.to_vec();
        jobs.sort_unstable();
        if jobs.first().unwrap().0 == jobs.last().unwrap().0
            || jobs
                .windows(2)
                .any(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1)
        {
            return;
        }
        let mut samples = trials.to_vec();
        samples.sort_unstable();
        let time = MixCost {
            batch: samples[samples.len() / 2],
            latency,
        };
        let (keys, rows): (Vec<_>, Vec<_>) = jobs.into_iter().unzip();
        let mix = self.mixed.entry(keys.clone()).or_default();
        if rows.iter().all(|&r| r == 0) {
            mix.gpu = Some(time);
        } else {
            mix.candidates.insert(rows, time);
        }
        mix.choices.clear();
        let Some(control) = mix.gpu.as_ref() else {
            return;
        };
        let gpu = control.batch;
        let best = mix
            .candidates
            .iter()
            .filter_map(|(split, sample)| Some((sample.adjusted(control)?, split)))
            .min();
        // Publish a consistent joint winner for all participants. An
        // empty split map explicitly selects the GPU for this participant.
        if let Some((cost, split)) = best {
            for (key, &rows) in keys.into_iter().zip(split) {
                let mut choice = Contended {
                    gpu: Some(gpu),
                    ..Default::default()
                };
                if rows > 0 && cost < gpu {
                    choice.splits.insert(rows, cost);
                }
                mix.choices.insert(key, choice);
            }
        }
    }

    pub(super) fn enter_tiles(&self, key: SharingKey) -> Option<InFlight<'_>> {
        if !self.mixed.is_empty() {
            let mut active = self.active_mix.lock().unwrap();
            let i = active.partition_point(|item| *item < key);
            active.insert(i, key);
            return Some(InFlight::Mixed(&self.active_mix, key));
        }
        if self.contended.is_empty() {
            return None;
        }
        self.active_tiles.fetch_add(1, Ordering::Relaxed);
        Some(InFlight::Count(&self.active_tiles))
    }

    pub(super) fn contention(&self, key: &SharingKey) -> Option<&Contended> {
        let active = if self.mixed.is_empty() {
            self.active_tiles.load(Ordering::Relaxed)
        } else {
            let jobs = self.active_mix.lock().unwrap();
            if let Some(choice) = self.mixed.get(&*jobs).and_then(|m| m.choices.get(key)) {
                return Some(choice);
            }
            jobs.len()
        };
        let levels = self.contended.get(key)?;

        levels
            .range(..=active)
            .rev()
            .map(|(_, v)| v)
            .find(|v| v.gpu.is_some() && !v.splits.is_empty())
    }

    /// Register warm (start, end) intervals on one ns clock for equally busy
    /// concurrent sessions, with equal calls per session. Use zero CPU rows for the tiled GPU control.
    /// Share this model across sessions on one device to track active calls.
    pub fn matmul_contention_trials(
        &mut self,
        shape: (usize, usize, usize),
        budget: usize,
        pipeline: bool,
        sessions: usize,
        cpu_rows: usize,
        trials: &[(u64, u64)],
    ) {
        if sessions < 2
            || cpu_rows >= shape.0
            || trials.is_empty()
            || !trials.len().is_multiple_of(sessions)
            || trials.iter().any(|(start, end)| end <= start)
        {
            return;
        }
        let mut times: Vec<_> = trials.iter().map(|&(a, b)| b - a).collect();
        times.sort_unstable();
        // Require separation from the fast quartile of the GPU control.
        // A split must also pay for the slowest session draining the batch.
        let time = if cpu_rows == 0 {
            times[times.len() / 4]
        } else {
            let begin = trials.iter().map(|t| t.0).min().unwrap();
            let end = trials.iter().map(|t| t.1).max().unwrap();
            let per_session = (trials.len() / sessions) as u64;
            times[times.len() * 3 / 4].max((end - begin).div_ceil(per_session))
        };
        let level = self
            .contended
            .entry((shape, budget, pipeline))
            .or_default()
            .entry(sessions)
            .or_default();
        if cpu_rows == 0 {
            level.gpu = Some(time);
        } else {
            level.splits.insert(cpu_rows, time);
        }
    }
}

fn upper_quartile(trials: &[u64]) -> Option<u64> {
    if trials.is_empty() || trials.contains(&0) {
        return None;
    }
    let mut times = trials.to_vec();
    times.sort_unstable();
    Some(times[times.len() * 3 / 4])
}

/// Paired wall times for an entire host-backed Float32 product at one
/// device budget. Include all copies and packing in the device time.
#[derive(Clone, Copy, Debug)]
pub struct MatmulSharing {
    pub cpu_ns: u64,
    pub device_ns: u64,
    /// Cost of dispatching and waiting for an empty task.
    pub worker_ns: u64,
}

impl CostModel {
    /// Synchronous creation of a session worker, excluding dispatch.
    /// When using setup costs, supply warm block and concurrent timings.
    pub fn matmul_worker_start(&mut self, ns: u64) {
        self.worker_start_ns = ns;
    }

    /// CPU time to prepare a missing Float32 panel for a (K,N) weight.
    pub fn matmul_packing(&mut self, shape: (usize, usize), ns: u64) {
        self.packing.insert(shape, ns);
    }

    /// Time a partial CPU MatMul including task dispatch. Exclude any setup
    /// already registered separately. Use a conservative percentile for noisy hosts.
    pub fn matmul_worker(&mut self, shape: (usize, usize, usize), wall_ns: u64) {
        let (m, k, n) = shape;
        self.worker_blocks.insert((k, n, m), wall_ns);
    }

    /// Validate a projected split with wall times from concurrent calls.
    /// Once provided, only validated blocks compete for this exact case.
    /// Rank by the upper quartile to account for scheduling contention.
    pub fn matmul_sharing_trials(
        &mut self,
        shape: (usize, usize, usize),
        budget: usize,
        pipeline: bool,
        cpu_rows: usize,
        trials: &[u64],
    ) {
        if cpu_rows == 0 || cpu_rows >= shape.0 {
            return;
        }
        let Some(time) = upper_quartile(trials) else {
            return;
        };
        self.joined
            .entry((shape, budget, pipeline))
            .or_default()
            .insert(cpu_rows, time);
    }

    /// Enable automatic row sharing for (M,K,N), available bytes and
    /// pipeline mode. Other shapes retain ordinary tiled execution.
    pub fn matmul_sharing(
        &mut self,
        shape: (usize, usize, usize),
        budget: usize,
        pipeline: bool,
        sample: MatmulSharing,
    ) {
        self.sharing.insert((shape, budget, pipeline), sample);
    }
}

/// Estimates for submatrices only. Whole-graph placement still requires
/// exact samples. Interpolate within the measured transfer range and
/// extend the largest sample at its average bandwidth.
fn copy_ns(table: &BTreeMap<usize, u64>, bytes: usize) -> f64 {
    let (&lo, &a) = match table.range(..=bytes).next_back() {
        Some(point) => point,
        None => return *table.first_key_value().unwrap().1 as f64,
    };
    if lo == bytes || lo == 0 {
        return a as f64;
    }
    match table.range(bytes..).next() {
        Some((&hi, &b)) => {
            a as f64 + (b as f64 - a as f64) * (bytes - lo) as f64 / (hi - lo) as f64
        }
        None => a as f64 * bytes as f64 / lo as f64,
    }
}

pub(super) struct TileCosts<'a> {
    model: &'a CostModel,
    launch: f64,
    per_mac: f64,
}

impl CostModel {
    pub(super) fn tile_costs(&self) -> Option<TileCosts<'_>> {
        if self.uploads.is_empty() || self.downloads.is_empty() {
            return None;
        }
        let mut launch = u64::MAX;
        let mut largest = 0.;
        let mut time = 0;
        for (&(op, m, k, n), &(_, ns)) in &self.ops {
            if op != Operation::MatMul || m == 0 || k == 0 || n == 0 {
                continue;
            }
            launch = launch.min(ns);
            let work = m as f64 * k as f64 * n as f64;
            if work > largest {
                largest = work;
                time = ns;
            }
        }
        if largest == 0. {
            return None;
        }
        Some(TileCosts {
            model: self,
            launch: launch as f64,
            per_mac: (time - launch) as f64 / largest,
        })
    }
    pub(super) fn cpu_ns(&self, op: &DeviceOp<'_>) -> Option<u64> {
        self.lookup(op).map(|t| t.0)
    }
}

impl TileCosts<'_> {
    pub fn upload(&self, bytes: usize) -> f64 {
        copy_ns(&self.model.uploads, bytes)
    }
    pub fn product_and_export(&self, m: usize, k: usize, n: usize) -> f64 {
        let compute = self
            .model
            .ops
            .get(&(Operation::MatMul, m, k, n))
            .map_or_else(
                || self.launch + self.per_mac * m as f64 * k as f64 * n as f64,
                |&(_, ns)| ns as f64,
            );
        compute + copy_ns(&self.model.downloads, 4 * m * n)
    }
}

/// Whole-graph measurements for one exact graph and batch shape. GPU
/// times include graph execution with resident inputs and device output.
/// Peaks include all inputs, retained weights and live intermediates.
#[derive(Clone, Copy, Debug)]
pub struct FusionCosts {
    pub cpu_ns: u64,
    pub separate_ns: u64,
    pub fused_ns: u64,
    pub separate_peak: usize,
    pub fused_peak: usize,
}

/// Preferred execution of a calibrated graph before backend eligibility checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionChoice {
    Cpu,
    Separate,
    Fused,
}

struct Sample {
    signature: Signature,
    costs: FusionCosts,
    preferred_fused: Option<bool>,
    upload_limits: Option<[u64; 2]>,
}

// An extra upload must cost strictly less than this many ns for at least
// three quarters of the warm calls to remain >5% faster than CPU.
fn upload_limit(trials: &[[u64; 3]], gpu: usize) -> u64 {
    if trials.len() < 9 {
        return 0;
    }
    let mut limits: Vec<_> = trials
        .iter()
        .map(|t| {
            if t[gpu] == 0 {
                return 0;
            }
            let boundary = (u128::from(t[0]) * 95).div_ceil(100) as u64;
            boundary.saturating_sub(t[gpu])
        })
        .collect();
    limits.sort_unstable();
    limits[limits.len() / 4]
}

/// Compare paired host-to-host trials, in (separate, fused) order.
/// Switch only if at least three quarters of pairs save over 5%.
/// Nine pairs minimum keeps a single outlier from deciding the result.
fn prefer_fused(incumbent: bool, trials: &[(u64, u64)]) -> bool {
    let wins = trials
        .iter()
        .filter(|&&(separate, fused)| {
            let (old, new) = if incumbent {
                (fused, separate)
            } else {
                (separate, fused)
            };
            new > 0 && u128::from(new) * 100 < u128::from(old) * 95
        })
        .count();
    incumbent ^ (trials.len() >= 9 && wins >= trials.len() - trials.len() / 4)
}

struct Regions {
    signature: Signature,
    choices: BTreeMap<usize, bool>,
}

struct Signature {
    nodes: Vec<(Node, Cardinality)>,
    outputs: Vec<ValueId>,
    inputs: Vec<tensor_engine_core::TensorDescriptor>,
}

impl Signature {
    fn new(graph: &ResolvedGraph<'_>) -> Self {
        let ir = graph.graph();
        Self {
            nodes: ir
                .nodes()
                .map(|(v, n)| (n.clone(), ir.cardinality(v)))
                .collect(),
            outputs: ir.outputs().to_vec(),
            inputs: ir
                .inputs()
                .iter()
                .map(|&v| graph.descriptor(v).expect("resolved input").clone())
                .collect(),
        }
    }

    fn matches(&self, graph: &ResolvedGraph<'_>) -> bool {
        let ir = graph.graph();
        self.outputs == ir.outputs()
            && self.inputs.len() == ir.inputs().len()
            && self
                .inputs
                .iter()
                .zip(ir.inputs())
                .all(|(ty, &v)| graph.descriptor(v) == Some(ty))
            && self
                .nodes
                .iter()
                .map(|(node, c)| (node, *c))
                .eq(ir.nodes().map(|(v, node)| (node, ir.cardinality(v))))
    }
}

impl CostModel {
    /// Price a single replacement ending at `root`. Measure pairs of
    /// (separate, fused) calls in ns with every other choice held fixed.
    /// Full-call samples include the shared transfer and live-buffer costs
    /// once. Fewer than nine pairs retain the supplied incumbent.
    /// Returns the preference before backend and budget checks.
    /// The root must be a required operation of this graph.
    pub fn region_trials(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        root: ValueId,
        incumbent_fused: bool,
        trials: &[(u64, u64)],
    ) -> Option<bool> {
        let ir = graph.graph();
        if !ir.nodes().any(|(v, n)| {
            v == root && ir.is_required(v) && !matches!(n, Node::Input { .. } | Node::Scalar { .. })
        }) {
            return None;
        }
        let group = self.regions.entry(rows).or_default();
        let index = group
            .iter()
            .position(|r| r.signature.matches(graph))
            .unwrap_or_else(|| {
                group.push(Regions {
                    signature: Signature::new(graph),
                    choices: BTreeMap::new(),
                });
                group.len() - 1
            });
        let fused = prefer_fused(incumbent_fused, trials);
        group[index].choices.insert(root.index(), fused);
        Some(fused)
    }

    pub(super) fn regions(
        &self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
    ) -> Option<&BTreeMap<usize, bool>> {
        self.regions
            .get(&rows)?
            .iter()
            .find(|r| r.signature.matches(graph))
            .map(|r| &r.choices)
    }

    /// Register a pair of GPU plans on a single-output graph. Replaces
    /// an earlier calibration with the same IR, descriptors and row count.
    pub fn fusion(&mut self, graph: &ResolvedGraph<'_>, rows: usize, costs: FusionCosts) {
        self.register(graph, rows, costs, None, None);
    }

    /// As in [Self::fusion], with paired end-to-end GPU times in ns
    /// (separate, fused), measured with alternating order. Keep the normal
    /// GPU policy unless at least 75% of pairs beat it by more than 5%.
    /// Supply at least nine pairs to permit a switch. The budget and CPU
    /// comparison still use the resident costs and actual cache hits.
    pub fn fusion_trials(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        costs: FusionCosts,
        incumbent_fused: bool,
        trials: &[(u64, u64)],
    ) {
        self.register(
            graph,
            rows,
            costs,
            Some(prefer_fused(incumbent_fused, trials)),
            None,
        );
    }

    /// Register interleaved [CPU, separate GPU, fused GPU] calls in ns.
    /// GPU calls include varying inputs and host output, with shared inputs
    /// cached. The same 75% / 5% guard as [Self::fusion_trials] applies
    /// to switching GPU variants, then to using the selected GPU over CPU.
    /// Fewer than nine observations retain CPU. A missing shared input
    /// adds its upload price at execution time.
    pub fn placement_trials(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        costs: FusionCosts,
        incumbent_fused: bool,
        trials: &[[u64; 3]],
    ) {
        let pairs: Vec<_> = trials.iter().map(|t| (t[1], t[2])).collect();
        self.register(
            graph,
            rows,
            costs,
            Some(prefer_fused(incumbent_fused, &pairs)),
            Some([upload_limit(trials, 1), upload_limit(trials, 2)]),
        );
    }

    fn register(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        costs: FusionCosts,
        preferred_fused: Option<bool>,
        upload_limits: Option<[u64; 2]>,
    ) {
        let samples = self.fusions.entry(rows).or_default();
        if let Some(existing) = samples.iter_mut().find(|s| s.signature.matches(graph)) {
            existing.costs = costs;
            existing.preferred_fused = preferred_fused;
            existing.upload_limits = upload_limits;
            return;
        }
        samples.push(Sample {
            signature: Signature::new(graph),
            costs,
            preferred_fused,
            upload_limits,
        });
    }

    /// Inputs already on this device need no upload. GPU alternatives
    /// have identical external I/O. Copies affect their competition with CPU.
    pub(super) fn fusion_choice(
        &self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        budget: usize,
        cached: impl Fn(usize) -> bool,
    ) -> Option<FusionChoice> {
        let rows = inputs.first()?.rows;
        let [output] = graph.output_descriptors() else {
            return None;
        };
        let sample = self
            .fusions
            .get(&rows)?
            .iter()
            .find(|s| s.signature.matches(graph))?;
        let costs = sample.costs;
        let ir = graph.graph();
        if ir.cardinality(ir.outputs()[0]) == Cardinality::Shared {
            return None;
        }
        let measured_io = sample.upload_limits.is_some();
        let mut transfers = if measured_io {
            0
        } else {
            u128::from(*self.downloads.get(&output.byte_size(rows).ok()?)?)
        };
        for (i, (&v, input)) in ir.inputs().iter().zip(inputs).enumerate() {
            let shared = ir.cardinality(v) == Cardinality::Shared;
            if input.is_constant != shared {
                return None;
            }
            if !ir.is_required(v) || (measured_io && !shared) {
                continue;
            }
            if !(shared && cached(i)) {
                transfers += u128::from(self.upload_ns(input.data.byte_len())?);
            }
        }
        let mut choice = FusionChoice::Cpu;
        let mut best = u128::from(costs.cpu_ns);
        for (mode, ns, peak) in [
            (
                FusionChoice::Separate,
                costs.separate_ns,
                costs.separate_peak,
            ),
            (FusionChoice::Fused, costs.fused_ns, costs.fused_peak),
        ] {
            // Ignore the preference when capacity rules out either plan.
            if costs.separate_peak.max(costs.fused_peak) <= budget
                && sample
                    .preferred_fused
                    .is_some_and(|f| f != (mode == FusionChoice::Fused))
            {
                continue;
            }
            if let Some(limits) = sample.upload_limits {
                if peak <= budget
                    && transfers < u128::from(limits[usize::from(mode == FusionChoice::Fused)])
                {
                    return Some(mode);
                }
                continue;
            }
            let time = u128::from(ns) + transfers;
            if peak <= budget && time < best {
                best = time;
                choice = mode;
            }
        }
        Some(choice)
    }
}

impl CostModel {
    /// Record CPU and resident device time, excluding host transfers.
    /// Shape is (row count, input width, output width).
    pub fn operation(
        &mut self,
        kind: Operation,
        shape: (usize, usize, usize),
        cpu_ns: u64,
        resident_ns: u64,
    ) {
        self.ops
            .insert((kind, shape.0, shape.1, shape.2), (cpu_ns, resident_ns));
    }
    /// Blocking host-to-device copy, including any transfer fence.
    pub fn upload(&mut self, bytes: usize, ns: u64) {
        self.uploads.insert(bytes, ns);
    }
    pub(super) fn upload_ns(&self, bytes: usize) -> Option<u64> {
        self.uploads.get(&bytes).copied()
    }

    /// Blocking device-to-host copy, including any transfer fence.
    pub fn download(&mut self, bytes: usize, ns: u64) {
        self.downloads.insert(bytes, ns);
    }

    fn lookup(&self, op: &DeviceOp<'_>) -> Option<(u64, u64)> {
        let [n] = *op.output.shape.as_slice() else {
            return None;
        };
        let [k] = *op.operands.first()?.descriptor.shape.as_slice() else {
            return None;
        };
        if op.output.dtype != DType::Float32
            || op
                .operands
                .iter()
                .any(|v| v.offset != 0 || v.descriptor.dtype != DType::Float32)
            || op.operands[0].is_constant
        {
            return None;
        }
        let kind = match (op.node, op.operands) {
            (Node::MatMul { .. }, [_, w]) if w.is_constant && w.descriptor.shape == [k, n] => {
                Operation::MatMul
            }
            (Node::Binary { op, .. }, [_, b]) if !b.is_constant && b.descriptor.shape == [k] => {
                match op {
                    BinaryOp::Add => Operation::Add,
                    BinaryOp::Mul => Operation::Mul,
                    _ => return None,
                }
            }
            (
                Node::Unary {
                    op: UnaryOp::Exp, ..
                },
                [_],
            ) => Operation::Exp,
            (Node::ReduceSum { axis: 0, .. }, [_]) => Operation::Sum,
            (Node::Softmax { .. }, [_]) => Operation::Softmax,
            _ => return None,
        };
        self.ops.get(&(kind, op.rows, k, n)).copied()
    }

    pub(super) fn place<D: Device>(
        &self,
        graph: &ResolvedGraph<'_>,
        plan: &Plan<'_>,
        inputs: &[TensorBatch<'_>],
        device: &D,
        placement: &Placement<'_, std::sync::Arc<D::Buffer>>,
        retained: impl Fn(ValueId) -> bool,
    ) -> Option<Vec<bool>> {
        if plan.fused.iter().any(Option::is_some) {
            return None;
        }
        let ir = graph.graph();
        let n = plan.storage.len();
        let mut cut = Cut::new(3 * n + 2);
        let mut readers = vec![Vec::new(); n];
        let mut steps = Vec::new();
        let mut max_workspace = 0;
        for (id, node) in ir
            .nodes()
            .filter(|(id, _)| ir.is_required(*id) && !plan.skip[id.index()])
        {
            let i = id.index();
            let rows = inputs.first()?.rows;
            if ir.cardinality(id) == Cardinality::Shared {
                return None;
            }
            let mut operands = Vec::new();
            for v in node.operands() {
                let owner = plan.storage[v.index()];
                if plan.selection(v).is_some()
                    || plan.converted(v).is_some()
                    || plan.start[v.index()].is_some()
                {
                    return None;
                }
                let constant = match *ir.node(owner) {
                    Node::Input { index } => inputs[index].is_constant,
                    _ => ir.cardinality(owner) == Cardinality::Shared,
                };
                operands.push(Operand {
                    descriptor: graph.descriptor(v)?,
                    offset: 0,
                    is_constant: constant,
                    is_converted: false,
                });
            }
            let op = DeviceOp {
                id,
                node: graph.node(id),
                operands: &operands,
                output: graph.descriptor(id)?,
                rows,
            };
            let (cpu, gpu) = self.lookup(&op)?;
            let reads = plan.reads(id, node);
            let workspace = device.workspace(&op);
            let fits = workspace
                .and_then(|w| placement.room(&reads, plan.byte_len[i], w))
                .is_some();
            let workspace = workspace.unwrap_or(0);
            max_workspace = max_workspace.max(workspace);
            for owner in &reads {
                readers[owner.index()].push(i + 2);
            }
            steps.push(Step {
                id,
                cpu,
                gpu,
                workspace,
                reads,
            });
            cut.edge(HOST, i + 2, if fits { gpu.into() } else { INF });
            cut.edge(i + 2, GPU, cpu.into());
        }
        for &out in ir.outputs() {
            readers[plan.storage[out.index()].index()].push(HOST);
        }
        for (id, node) in ir.nodes() {
            let i = id.index();
            if readers[i].is_empty() {
                continue;
            }
            let producer = if matches!(node, Node::Input { .. }) {
                if placement.get(id).is_some() {
                    continue;
                }
                HOST
            } else {
                i + 2
            };
            // One auxiliary vertex per direction charges each *owner*
            // once even when the value fans out through multiple views.
            let up = n + 2 + i;
            let down = 2 * n + 2 + i;
            let bytes = plan.byte_len[i];
            if readers[i].iter().any(|&r| r != HOST) {
                cut.edge(producer, up, (*self.uploads.get(&bytes)?).into());
                for &r in &readers[i] {
                    cut.edge(up, r, INF);
                }
            }
            if producer != HOST {
                cut.edge(down, producer, (*self.downloads.get(&bytes)?).into());
                for &r in &readers[i] {
                    cut.edge(r, down, INF);
                }
            }
        }
        let (host, lower_bound) = cut.solve();
        let mut decisions: Vec<_> = host[2..2 + n].iter().map(|&v| !v).collect();
        if steps.len() > 1 && !placement.fits_all(max_workspace) {
            // The cut prices one transfer per owner. Under pressure, replay
            // its decisions on the same ledger used for real evictions.
            let score =
                |choices: &[bool]| self.estimate(ir, plan, placement, &steps, choices, &retained);
            // The unconstrained cut is a lower bound. If no additional
            // transfers were needed, no alternative can improve its score.
            if let Some(mut best) = score(&decisions)
                && best > lower_bound
            {
                // Bound planning work on large graphs. Try moving individual
                // producers or readers to CPU, as well as the whole graph.
                let mut winner = decisions.clone();
                for step in steps.iter().filter(|s| !host[s.id.index() + 2]).take(32) {
                    let i = step.id.index();
                    decisions[i] = false;
                    if let Some(ns) = score(&decisions)
                        && ns < best
                    {
                        winner.clone_from(&decisions);
                        best = ns;
                    }
                    decisions[i] = true;
                }
                if steps.iter().map(|s| u128::from(s.cpu)).sum::<u128>() < best {
                    winner.fill(false);
                }
                decisions = winner;
            }
        }
        Some(decisions)
    }
    /// Simulate a complete call, including cache hits, final exports and
    /// host copies that survive subsequent device-side eviction.
    fn estimate<B>(
        &self,
        ir: &tensor_engine_ir::Graph,
        plan: &Plan<'_>,
        placement: &Placement<'_, B>,
        steps: &[Step],
        choices: &[bool],
        retained: &impl Fn(ValueId) -> bool,
    ) -> Option<u128> {
        let mut state = placement.snapshot();
        let mut local: Vec<_> = ir
            .nodes()
            .map(|(_, node)| matches!(node, Node::Input { .. }))
            .collect();
        let mut cost = 0u128;
        for step in steps {
            let i = step.id.index();
            if choices[i] {
                cost += u128::from(step.gpu);
                let victims =
                    state.victims(&step.reads, plan.byte_len[i], step.workspace, |v| {
                        local[v.index()]
                    })?;
                for v in victims {
                    let j = v.index();
                    if !local[j] {
                        cost += u128::from(*self.downloads.get(&plan.byte_len[j])?);
                        local[j] = true;
                    }
                    state.remove(v);
                }
                for &v in &step.reads {
                    if state.get(v).is_none() {
                        cost += u128::from(*self.uploads.get(&plan.byte_len[v.index()])?);
                        state.insert(v, ());
                    }
                }
                state.insert(step.id, ());
            } else {
                cost += u128::from(step.cpu);
                for &v in &step.reads {
                    let j = v.index();
                    if !local[j] {
                        cost += u128::from(*self.downloads.get(&plan.byte_len[j])?);
                        local[j] = true;
                    }
                }
                local[i] = true;
            }
            for &v in &step.reads {
                state.consumed(v, step.id.index());
                if plan.last_use[v.index()] == i && !retained(v) {
                    state.remove(v);
                }
            }
        }
        for &v in ir.outputs() {
            let j = plan.storage[v.index()].index();
            if !local[j] {
                cost += u128::from(*self.downloads.get(&plan.byte_len[j])?);
                local[j] = true;
            }
        }
        Some(cost)
    }
}

struct Step {
    id: ValueId,
    cpu: u64,
    gpu: u64,
    workspace: usize,
    reads: Vec<ValueId>,
}

const HOST: usize = 0;
const GPU: usize = 1;
// Every finite path includes a u64 cost. Larger capacities represent constraints.
const INF: u128 = u128::MAX / 2;

struct Edge {
    to: usize,
    reverse: usize,
    left: u128,
}
struct Cut(Vec<Vec<Edge>>);
impl Cut {
    fn new(n: usize) -> Self {
        Self((0..n).map(|_| Vec::new()).collect())
    }
    fn edge(&mut self, a: usize, b: usize, cost: u128) {
        let (i, j) = (self.0[a].len(), self.0[b].len());
        self.0[a].push(Edge {
            to: b,
            reverse: j,
            left: cost,
        });
        self.0[b].push(Edge {
            to: a,
            reverse: i,
            left: 0,
        });
    }
    // Edmonds-Karp. After the last augmentation the vertices reachable
    // from HOST form the CPU side of the minimum cut.
    fn solve(mut self) -> (Vec<bool>, u128) {
        let mut total = 0;
        let mut parent = vec![None; self.0.len()];
        let mut queue = VecDeque::new();
        loop {
            parent.fill(None);
            parent[HOST] = Some((HOST, 0));
            queue.clear();
            queue.push_back(HOST);
            while let Some(a) = queue.pop_front() {
                if a == GPU {
                    break;
                }
                for (j, e) in self.0[a].iter().enumerate() {
                    if e.left > 0 && parent[e.to].is_none() {
                        parent[e.to] = Some((a, j));
                        queue.push_back(e.to);
                    }
                }
            }
            if parent[GPU].is_none() {
                return (parent.iter().map(Option::is_some).collect(), total);
            }
            let mut flow = INF;
            let mut b = GPU;
            while b != HOST {
                let (a, j) = parent[b].unwrap();
                flow = flow.min(self.0[a][j].left);
                b = a;
            }
            total += flow;
            b = GPU;
            while b != HOST {
                let (a, j) = parent[b].unwrap();
                let rev = self.0[a][j].reverse;
                self.0[a][j].left -= flow;
                self.0[b][rev].left += flow;
                b = a;
            }
        }
    }
}

#[test]
fn paired_fusion_requires_consistent_material_gains() {
    assert!(!prefer_fused(false, &[(100, 70); 8]));
    assert!(!prefer_fused(false, &[(100, 95); 12]));
    assert!(prefer_fused(true, &[(96, 100); 12]));
    let mut pairs = [(100, 94); 12];
    pairs[..3].fill((1, u64::MAX));
    assert!(prefer_fused(false, &pairs));
    pairs[3] = (99, 100);
    assert!(!prefer_fused(false, &pairs));
    assert!(!prefer_fused(true, &[(1, u64::MAX); 9]));
}

#[test]
fn placement_requires_consistent_savings_after_uploads() {
    let mut trials = [[100, 90, 95]; 12];
    assert_eq!(upload_limit(&trials[..8], 1), 0);
    assert_eq!(upload_limit(&trials, 2), 0);
    trials[..3].fill([100, u64::MAX, 0]);
    assert_eq!(upload_limit(&trials, 1), 5);
    trials[3] = [100, 95, 80];
    assert_eq!(upload_limit(&trials, 1), 0);
    assert_eq!(upload_limit(&[[101, 95, 0]; 9], 1), 1);
}

#[test]
fn concurrent_trials_follow_active_scopes_and_skip_incomplete_levels() {
    let mut model = CostModel::default();
    let key = ((32, 8, 5), 480, false);
    assert!(model.enter_tiles(key).is_none());
    for (sessions, rows, time) in [
        (2, 0, 100),
        (2, 8, 80),
        (3, 0, 150),
        (4, 0, 200),
        (4, 16, 130),
    ] {
        model.matmul_contention_trials(key.0, key.1, key.2, sessions, rows, &[(0, time); 4]);
    }
    model.matmul_contention_trials(key.0, key.1, key.2, 3, 8, &[(1, 1); 3]);
    model.matmul_contention_trials(key.0, key.1, key.2, 3, 32, &[(0, 1); 3]);
    model.matmul_contention_trials(
        key.0,
        key.1,
        key.2,
        2,
        12,
        &[(0, 50), (0, 50), (50, 100), (150, 200)],
    );
    let _first = model.enter_tiles(key).unwrap();
    assert!(model.contention(&key).is_none());
    std::thread::scope(|s| {
        s.spawn(|| {
            let _second = model.enter_tiles(key).unwrap();
            assert_eq!(model.contention(&key).unwrap().gpu, Some(100));
            assert_eq!(model.contention(&key).unwrap().splits[&12], 100);
            let _third = model.enter_tiles(key).unwrap();
            assert_eq!(model.contention(&key).unwrap().splits[&8], 80);
            let _fourth = model.enter_tiles(key).unwrap();
            assert_eq!(model.contention(&key).unwrap().splits[&16], 130);
            assert!(model.contention(&(key.0, key.1, true)).is_none());
        });
    });
    assert!(model.contention(&key).is_none());
}

#[test]
fn mixed_trials_match_the_live_multiset_and_revert_on_exit() {
    let a = ((512, 1024, 1024), 2 << 20, true);
    let b = ((2048, 1024, 1024), 2 << 20, true);
    let c = ((512, 2048, 1024), 4 << 20, true);
    let mut model = CostModel::default();
    model.matmul_contention_trials(a.0, a.1, true, 2, 0, &[(0, 100); 2]);
    model.matmul_contention_trials(a.0, a.1, true, 2, 64, &[(0, 80); 2]);
    model.matmul_mixed_trials(&[(a, 0), (b, 0)], &[150]);
    model.matmul_mixed_trials(&[(b, 256), (a, 0)], &[90, 100, 400]);
    model.matmul_mixed_trials(&[(a, 128), (b, 0)], &[110]);
    model.matmul_mixed_trials(&[(a, 128), (c, 0)], &[70]);
    model.matmul_mixed_trials(&[(a, 0), (c, 0)], &[90]);
    model.matmul_mixed_trials(&[(a, 0), (a, 0), (b, 0)], &[190]);
    model.matmul_mixed_trials(&[(a, 128), (a, 64), (b, 0)], &[50]);
    model.matmul_mixed_trials(&[(a, 512), (b, 0)], &[1]);
    // Updating a measured candidate replaces its earlier, faster sample.
    model.matmul_mixed_trials(&[(a, 64), (c, 0)], &[50]);
    model.matmul_mixed_trials(&[(c, 0), (a, 64)], &[120]);
    let _a = model.enter_tiles(a).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _b = model.enter_tiles(b).unwrap();
            assert!(model.contention(&a).unwrap().splits.is_empty());
            assert_eq!(model.contention(&b).unwrap().splits[&256], 100);
            let _extra = model.enter_tiles(a).unwrap();
            assert_eq!(model.contention(&a).unwrap().splits[&64], 80);
        });
    });
    assert!(model.contention(&a).is_none());
    for other in [(c.0, c.1, false), (c.0, 1, true), a] {
        let _guard = model.enter_tiles(other).unwrap();
        assert_eq!(model.contention(&a).unwrap().splits[&64], 80);
    }
    let _c = model.enter_tiles(c).unwrap();
    assert_eq!(model.contention(&a).unwrap().splits[&128], 70);
}

#[test]
fn fair_splits_price_shape_tails_and_slowest_session_separately() {
    let a = ((512, 1024, 1024), 2 << 20, true);
    let b = ((2048, 1024, 1024), 2 << 20, true);
    let mut model = CostModel::default();
    let split = [(a, 128), (a, 128), (b, 0)];
    let control = [(b, 0), (a, 0), (a, 0)];
    let choice = |model: &CostModel| {
        model.mixed[&vec![a, a, b]].choices[&a]
            .splits
            .get(&128)
            .copied()
    };
    let short = [100; 20];
    let long = [1000; 20];
    let mut tail = short;
    tail[0..3].fill(150);
    // Three slow samples in 40 affect A's p95. Pooling with B hides them.
    model.matmul_fair_trials(&split, &[80], &[&tail, &short, &long]);
    model.matmul_fair_trials(&control, &[100], &[&long, &short, &short]);
    assert_eq!(choice(&model), None);
    // One outlier misses the pooled p95 but raises one session's mean.
    let mut stalled = short;
    stalled[0] = 1100;
    model.matmul_fair_trials(&split, &[80], &[&stalled, &short, &long]);
    assert_eq!(choice(&model), None);
    // Both metrics up 10% incur one penalty. B has a different baseline.
    model.matmul_fair_trials(&split, &[80], &[&[110; 20], &short, &long]);
    assert_eq!(choice(&model), Some(88));
    model.matmul_fair_trials(&split, &[1], &[&[0; 20], &short, &long]);
    model.matmul_fair_trials(&split, &[1], &[&short, &short]);
    model.matmul_fair_trials(&split, &[1], &[&[1], &short, &long]);
    assert_eq!(choice(&model), Some(88));
    model.matmul_mixed_trials(&split, &[1]);
    assert!(model.mixed[&vec![a, a, b]].choices.is_empty());
}
