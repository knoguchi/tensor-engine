//! Synchronous execution with a single optional device and CPU fallback.
mod admission;
mod preflight;
pub use preflight::{BackendPlan, BackendStep, Fallback};
mod pipeline;
pub use pipeline::{
    BatchDecision, BatchStats, ObservationDevice, RepeatResult, RepeatedRegion, ResidentChain,
    ResidentMemory, ResidentOutputs, ResidentPipeline, ResidentStorage, SliceUpdate, StepBoundary,
    StorageIdentity,
};
mod replay;
mod scan;
pub use replay::{PlanCache, PlanCacheStats};
pub(crate) mod inputs;
mod shared;
mod stream;
use super::{
    FusionChoice, Plan, Pool, Scratch, State, check_inputs, check_outputs, internal,
    placement::Placement,
};
pub use admission::{Admission, SharedDeviceBudget};
pub use shared::SharedModelCache;
use std::sync::Arc;
use std::time::{Duration, Instant};
pub use stream::{HostStreamStats, StreamStats, TileIo};
use tensor_engine_core::memory::{Space, hold};
use tensor_engine_core::{
    BufferView, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::{Cardinality, Node, ResolvedGraph, ValueId};

/// A logical operand within a possibly larger device buffer.
pub struct Operand<'a> {
    pub descriptor: &'a TensorDescriptor,
    /// Byte offset from the start of the buffer, including nested views.
    pub offset: usize,
    /// One stored tensor supplies every logical row.
    pub is_constant: bool,
    /// The operand is `(dequantize x)`, and this is the `Int8` tensor `x`. The
    /// product is the one with the `Float32` elements, so it must not round the
    /// left operand. Only for [Device::converts_matrices]. `x` can also be the
    /// matrix bank of a selected product. The indices then have any leading
    /// dimensions that broadcast with those of the left operand.
    pub is_converted: bool,
}

/// Everything needed to decide whether to run one materialized operation.
pub struct DeviceOp<'a> {
    pub id: ValueId,
    pub node: &'a Node,
    /// In the order returned by [Node::operands]. For a selected product
    /// these are the left input, the matrix bank and the UInt32 indices.
    pub operands: &'a [Operand<'a>],
    pub output: &'a TensorDescriptor,
    /// Number of rows to produce. Shared intermediates produce one row.
    pub rows: usize,
}

/// A contiguous resident output either shares its allocation or occupies
/// a compact device buffer when the backend requires stronger alignment.
pub enum ResidentSlice<B> {
    View(B),
    Copy(B),
}

/// Backend graph-buffer capacities, including allocations held across calls.
/// Independent of the logical storage ledger and plan hit counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidentPoolStats {
    pub allocations: u64,
    pub reuses: u64,
    pub reserved_bytes: usize,
    pub free_bytes: usize,
    pub peak_reserved_bytes: usize,
}

/// Executable graph counters. The first launch counts as a capture only.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionStats {
    pub captures: u64,
    pub replays: u64,
    pub invalidations: u64,
}

/// Backend for [execute_on]. Calls are synchronous except for explicit
/// queue submission. Buffers own their allocations, including on error.
/// Treat inputs as immutable.
pub trait Device {
    type Buffer;

    /// Equivalent activation bytes per additional dispatch and dispatches per
    /// binary concatenation for resident shared-input products. None keeps
    /// the byte-only estimate on backends without a calibration.
    fn projection_dispatch_cost(&self) -> Option<(usize, usize)> {
        None
    }

    /// Grouped row kernels issued by this backend. None means the backend
    /// does not offer resident grouped row products.
    fn grouped_row_dispatches(&self) -> Option<u64> {
        None
    }

    fn region_stats(&self) -> RegionStats {
        RegionStats::default()
    }
    /// Allow this backend to create automatic replay regions.
    fn enable_automatic_replay(&mut self) {}

    fn region_replay_enabled(&self) -> bool {
        false
    }

    /// Queue a compatible operation. Hold all arguments until flush. A
    /// declined operation must not submit work or modify the region.
    fn stage_region(
        &mut self,
        _graph: u64,
        _op: &DeviceOp<'_>,
        _inputs: &[Arc<Self::Buffer>],
    ) -> Result<Option<Arc<Self::Buffer>>, TensorError> {
        Ok(None)
    }

    /// Submit queued work before an observation or incompatible operation.
    fn flush_region(&mut self) -> Result<(), TensorError> {
        Ok(())
    }
    /// Abandon a partially prepared region on failure.
    fn discard_region(&mut self) {}
    /// Release executables when the pipeline forgets the defining graph.
    fn forget_regions(&mut self, _graph: u64) {}

    /// Build a deterministic fusion provider for one resident graph shape.
    /// The provider must not retain input data or device buffers. Pipelines
    /// opt in explicitly and reuse the provider with cached structural plans.
    fn resident_fusion(
        &self,
        _graph: &ResolvedGraph<'_>,
        _rows: usize,
    ) -> Option<Box<dyn Fusion<Self> + Send>>
    where
        Self: Sized,
    {
        None
    }

    /// Accept ordered Float32 scans with 1..=128 state rows.
    fn supports_rank_one_scan(&self) -> bool {
        false
    }

    /// Initial state, key, target, query, decay and gain with byte offsets.
    /// Return final state and time-major projections, with no scratch space.
    fn enqueue_scan(
        &mut self,
        _shape: [usize; 4],
        _inputs: &[&Self::Buffer],
        _offsets: [usize; 6],
    ) -> Result<(Self::Buffer, Self::Buffer), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "unsupported rank-one scan",
        ))
    }

    /// Compact a dense UInt32 buffer for an immutable axis-zero bank.
    /// Return ascending distinct IDs on the host and their zero-based ranks
    /// in original order on device. Validate all IDs before exposing results.
    /// Implementations use at most count + min(count, blocks) + 1 device words
    /// beyond the input. No implicit full-buffer host fallback.
    fn compact_indices(
        &mut self,
        _ids: &Self::Buffer,
        _count: usize,
        _blocks: usize,
    ) -> Result<(Vec<u32>, Self::Buffer), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "resident index compaction unsupported",
        ))
    }

    /// Logical payload length for validating local row selection buffers.
    fn selection_bytes(&self, _buffer: &Self::Buffer) -> Option<usize> {
        None
    }

    /// Pack every row whose rank lies in the half-open window. Return the
    /// count, packed features, ranks relative to the window and original row
    /// positions. Only the count crosses to the host. Rows contain whole words.
    #[allow(clippy::type_complexity)]
    fn pack_rows(
        &mut self,
        _features: &Self::Buffer,
        _ranks: &Self::Buffer,
        _rows: usize,
        _window: std::ops::Range<u32>,
    ) -> Result<(usize, Self::Buffer, Self::Buffer, Self::Buffer), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "resident row packing unsupported",
        ))
    }

    /// Restore rows using the distinct, in-bounds positions from pack_rows.
    /// Values have a fixed row width in 32-bit words.
    fn scatter_rows(
        &mut self,
        _output: &mut Self::Buffer,
        _positions: &Self::Buffer,
        _values: &Self::Buffer,
        _count: usize,
    ) -> Result<(), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "resident row scatter unsupported",
        ))
    }

    /// Resolve resident UInt32 IDs to physical cache slots. Return only
    /// (missing block, destination slot) pairs, the distinct count and device
    /// ranks. Protect all hits before assigning misses in circular order.
    /// u32::MAX denotes a vacant slot. Never fall back to downloading IDs.
    #[allow(clippy::type_complexity)]
    fn lookup_blocks(
        &mut self,
        _ids: &Self::Buffer,
        _count: usize,
        _blocks: usize,
        _slots: &[u32],
        _hand: usize,
    ) -> Result<(Vec<(u32, u32)>, usize, Self::Buffer), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "device block lookup unsupported",
        ))
    }
    /// Allocate an initialized bank of immutable weight slots.
    fn weight_bank(&mut self, _bytes: usize) -> Result<Self::Buffer, TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "device weight banks unsupported",
        ))
    }
    /// Patch an exclusively owned bank and complete the host copy before return.
    fn write_blocks(
        &mut self,
        _bank: &mut Self::Buffer,
        _offset: usize,
        _src: BufferView<'_>,
    ) -> Result<(), TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidGraph,
            "device weight uploads unsupported",
        ))
    }

    /// Additional peak workspace in bytes, or None for an unsupported call.
    /// Check the shapes, types, offsets and constant operands here.
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize>;
    /// Opt into MatMul with an implicit axis-zero Gather. On acceptance
    /// `compute` receives three buffers in the order specified by DeviceOp.
    /// Validate indices and return IndexOutOfRange for invalid selections.
    fn selected_workspace(&self, _op: &DeviceOp<'_>) -> Option<usize> {
        None
    }
    /// Whether `workspace` and `compute` accept an `Int8` matrix with
    /// [Operand::is_converted] as the right operand of MatMul. Otherwise, the
    /// matrix is converted before the call.
    fn converts_matrices(&self) -> bool {
        false
    }
    /// Supports a resident three-word accumulator for integer K panels.
    fn supports_integer_panels(&self) -> bool {
        false
    }

    /// Multiply packed `[rows,K]` and `[K,N]` integer panels. Initialize the
    /// accumulator on the first call, then add without narrowing. Return
    /// three native u64 words per output, least significant word first.
    fn integer_panel(
        &mut self,
        _op: &DeviceOp<'_>,
        _inputs: [&Self::Buffer; 2],
        _previous: Option<Self::Buffer>,
    ) -> Result<Self::Buffer, TensorError> {
        Err(TensorError::new(
            ErrorCode::UnsupportedDType,
            "integer panels unavailable",
        ))
    }

    /// Optional implementation name for the most recent successful compute.
    /// Queried only when profiling a non-fused device operation.
    fn last_kernel(&self) -> Option<&'static str> {
        None
    }
    /// Can a fresh host upload serve as the output of this binary op?
    /// The backend must require no extra workspace or resident writes.
    fn supports_binary_upload(&self, _op: &DeviceOp<'_>) -> bool {
        false
    }

    /// Upload one operand into fresh storage and overwrite only that copy.
    /// The other operand may be an aliased resident view.
    fn enqueue_binary_upload(
        &mut self,
        op: &DeviceOp<'_>,
        _resident: &Self::Buffer,
        _upload: BufferView<'_>,
        _upload_first: bool,
    ) -> Result<Self::Buffer, TensorError> {
        Err(internal(op.id, "does not support binary upload"))
    }

    /// Copy a whole storage allocation to the device.
    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError>;
    /// Can this export share its source without a compact allocation?
    fn shares_resident_slice(
        &self,
        _source: &Self::Buffer,
        _range: std::ops::Range<usize>,
    ) -> bool {
        false
    }
    /// Export a contiguous byte range in a resident buffer. Views must keep
    /// the allocation alive and apply the offset on every read. Return None
    /// for the portable host-staging path. Never expose allocation padding.
    fn resident_slice(
        &mut self,
        _owner: &Arc<Self::Buffer>,
        _range: std::ops::Range<usize>,
    ) -> Result<Option<ResidentSlice<Self::Buffer>>, TensorError> {
        Ok(None)
    }
    /// Queue a validated patch. Return a replacement when sharing prevents
    /// reuse. Only mutate an exclusive allocation owned by this queue.
    fn enqueue_update(
        &mut self,
        _target: &mut Arc<Self::Buffer>,
        _patch: &Self::Buffer,
        _update: SliceUpdate,
        _available: usize,
    ) -> Result<Option<Self::Buffer>, TensorError> {
        Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            "resident slice updates unsupported",
        ))
    }
    /// Replace a completed panel, reusing its allocation when possible.
    /// Release the previous allocation before growing or replacing it.
    fn upload_panel(
        &mut self,
        previous: Option<Self::Buffer>,
        data: BufferView<'_>,
    ) -> Result<Self::Buffer, TensorError> {
        drop(previous);
        self.upload(data)
    }

    /// Queue a varying input for ordered consumers. The caller can reuse
    /// its bytes immediately. Deferred backends must own any staging memory
    /// through completion. The default performs the normal blocking upload.
    fn enqueue_input(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError> {
        self.upload(data)
    }
    /// After the preceding kernel has been enqueued, copy a host input on
    /// a separate queue. Own staging until completion and order subsequent
    /// kernels after the transfer before returning the buffer. Decline
    /// before submission if the input exceeds the lookahead byte limit.
    fn prefetch_input(
        &mut self,
        _data: BufferView<'_>,
        _limit: usize,
    ) -> Result<Option<Self::Buffer>, TensorError> {
        Ok(None)
    }
    /// Optionally start a readback of this immutable result. Keep the
    /// transfer alive until download or buffer destruction, even on errors.
    /// Decline before submission if staging would exceed the host limit.
    fn prefetch(&mut self, _buffer: &mut Self::Buffer, _limit: usize) -> Result<bool, TensorError> {
        Ok(false)
    }
    /// Copy the whole allocation into an equally sized host buffer.
    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError>;

    /// Direct result download. Backends writing every byte can use
    /// MutableBufferView::overwrite_bytes to avoid redundant initialization.
    fn download_output(
        &mut self,
        buffer: &Self::Buffer,
        data: &mut tensor_engine_core::MutableBufferView<'_>,
    ) -> Result<(), TensorError> {
        self.download(buffer, data.zeroed_bytes()?)
    }
    /// Return a new dense buffer with the specified output shape and row count.
    /// Each input buffer is paired with the corresponding operand in `op`.
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError>;

    /// Submit a computation in order. Backends that defer work must keep all
    /// allocations valid through their last queued use, even after drop.
    /// Downloads must wait for producers, including queued input copies.
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.compute(op, inputs)
    }

    /// Optionally add a dense Float32 product into an initialized output
    /// with no extra workspace. Return false without modifying the output
    /// to request host accumulation. Dimensions are (M,K,N).
    fn accumulate_matmul(
        &mut self,
        _shape: (usize, usize, usize),
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Add a dense Float64 product to an initialized Float64 result with
    /// no extra workspace. Decline without writing to merge on the host.
    fn accumulate_matmul_f64(
        &mut self,
        _shape: (usize, usize, usize),
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Add a direct Int8 or Q8_0 panel product to a Float32 output using
    /// at most the workspace of the same standalone operation. Decline
    /// without modifying the accumulator to merge partials on the host.
    fn accumulate_quantized(
        &mut self,
        _op: &DeviceOp<'_>,
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<bool, TensorError> {
        Ok(false)
    }

    /// Reusable pinned byte capacities for two weight slots, two input
    /// slots and the optional output staging slot, in that order.
    fn k_pinned_capacity(&self) -> [usize; 5] {
        [0; 5]
    }

    /// Stream dense Float32 (M,K,N) with a single output tile and two
    /// input slots sharing the planned tile depth. Return actual upload
    /// and peak device bytes, or None before submission to run synchronously.
    fn pipeline_contraction(
        &mut self,
        _shape: [usize; 3],
        _tile: [usize; 3],
        _x: &[f32],
        _w: &[f32],
        _out: &mut [u8],
    ) -> Result<Option<(usize, usize)>, TensorError> {
        Ok(None)
    }

    /// Optionally execute a host-backed tiled Float32 product. Return the
    /// actual upload bytes after completing all output writes. Decline with
    /// None before submission. Stay within the plan's device peak.
    fn pipeline_matmul(
        &mut self,
        _plan: &crate::MatmulTiles,
        _x: &[f32],
        _w: &[f32],
        _out: &mut [u8],
    ) -> Result<Option<usize>, TensorError> {
        Ok(None)
    }

    /// Opt in to ordered submission across resident graphs. The device must
    /// retain queued resources, protect pending reads against host overwrites
    /// and report errors from the whole chain at the next finish.
    fn supports_resident_queue(&self) -> bool {
        false
    }

    /// Retain idle scratch across submissions within the given total graph
    /// buffer capacity. None restores the backend's normal recycling policy.
    /// Trimming must never invalidate outstanding views or queued commands.
    fn set_resident_pool_limit(&mut self, _bytes: Option<usize>) {}

    fn resident_pool_stats(&self) -> Option<ResidentPoolStats> {
        None
    }

    /// Start queued work before a host upload under memory pressure.
    /// Return true only when wait_prefix can fence all uses so far.
    fn commit_prefix(&mut self) -> bool {
        false
    }

    /// Wait for the last committed prefix. Later commands and their
    /// resources remain pending until finish, including deferred checks.
    fn wait_prefix(&mut self) -> Result<(), TensorError> {
        self.finish()
    }

    /// Drain queued work and report deferred errors before the session returns.
    fn finish(&mut self) -> Result<(), TensorError> {
        Ok(())
    }
}

/// An alternative implementation of one output from earlier storage owners.
/// Its peak device storage is its inputs plus its output, with no scratch.
#[derive(Clone)]
pub struct Replacement {
    pub name: &'static str,
    pub inputs: Vec<ValueId>,
}

/// Graph-specific kernels. Only offer equivalent replacements
/// for the bound graph and resolved shapes. The runtime can decline them
/// before pruning, e.g. for small budgets or inputs restricted to the host.
pub trait Fusion<D: Device> {
    /// See [Device::stage_region]. Custom extensions default to a boundary.
    fn stage_region(
        &self,
        _device: &mut D,
        _graph: u64,
        _op: &DeviceOp<'_>,
        _inputs: &[Arc<D::Buffer>],
    ) -> Result<Option<Arc<D::Buffer>>, TensorError> {
        Ok(None)
    }

    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement>;

    /// Opt in to batches of multiple logical rows. Existing kernels only
    /// receive single-row calls unless they explicitly support this layout.
    fn select_batch(
        &self,
        _graph: &ResolvedGraph<'_>,
        _id: ValueId,
        _rows: usize,
    ) -> Option<Replacement> {
        None
    }

    /// Choose the calibrated GPU variant. The default compares no
    /// replacements with regular selection, preserving batch opt-in.
    fn select_priced(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        if !fused {
            None
        } else if rows == 1 {
            self.select(graph, id)
        } else {
            self.select_batch(graph, id, rows)
        }
    }

    /// Select one calibrated replacement independently of the graph outputs.
    fn select_region(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        self.select_priced(graph, id, rows, fused)
    }

    fn compute(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        inputs: &[&D::Buffer],
    ) -> Result<D::Buffer, TensorError>;

    /// Submit on the device queue. Synchronous extensions wait for inputs
    /// by default. Overrides must follow [Device::enqueue] ordering.
    fn enqueue(
        &self,
        device: &mut D,
        op: &DeviceOp<'_>,
        inputs: &[&D::Buffer],
    ) -> Result<D::Buffer, TensorError> {
        device.finish()?;
        self.compute(device, op, inputs)
    }
}

/// Run supported operations on `device` when their operands, output and
/// workspace fit in `budget` bytes. Other operations run on the CPU.
/// The budget covers logical device storage within this call. A zero budget
/// disables the device. Device errors propagate and invalidate all outputs.
pub fn execute_on<D: Device>(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    outputs: &mut [TensorBatchOutput<'_>],
    device: &mut D,
    budget: usize,
) -> Result<(), TensorError> {
    DeviceSession::new(device).execute(graph, inputs, &[], outputs, budget)
}

/// One materialized node. Elapsed wall time includes placement, synchronous
/// transfers, compute and release. Bytes cover runtime transfers triggered by
/// this node, excluding final export and backend-private workspace.
#[derive(Debug, Clone)]
pub struct OpProfile {
    /// Synchronous compute without transfers. None for tiled operations.
    pub compute_elapsed: Option<Duration>,
    pub id: ValueId,
    pub selected: bool,
    /// Backend implementation, when reported by the device.
    pub kernel: Option<&'static str>,
    pub fused: Option<&'static str>,
    pub on_device: bool,
    /// Rows assigned to the CPU alongside a device MatMul. Zero for unsplit calls.
    pub shared_cpu_rows: usize,
    pub elapsed: Duration,
    pub uploaded: usize,
    pub downloaded: usize,
}

/// Shared graph inputs on a device, by position. [DeviceSession::with_cache]
/// takes them over from an earlier session with the same device.
pub struct DeviceCache<B> {
    weights: std::collections::BTreeMap<usize, Weight<B>>,
    bytes: usize,
}

impl<B> Default for DeviceCache<B> {
    fn default() -> Self {
        Self {
            weights: Default::default(),
            bytes: 0,
        }
    }
}

impl<B> DeviceCache<B> {
    pub(super) fn buffers(&self) -> impl Iterator<Item = &Arc<B>> {
        self.weights.values().map(|w| &w.buffer)
    }
    pub(super) fn retain_matching(
        &mut self,
        keep: impl Fn(usize, [u8; 16], &TensorDescriptor) -> bool,
    ) {
        self.weights.retain(|&i, w| keep(i, w.key, &w.descriptor));
        self.bytes = self.slots().map(|(_, n, _)| n).sum();
    }
    pub(super) fn slots(&self) -> impl Iterator<Item = (usize, usize, u8)> + '_ {
        self.weights.iter().map(|(&slot, w)| {
            (
                slot,
                w.descriptor.byte_size(1).expect("validated shared input"),
                w.recent,
            )
        })
    }

    pub(super) fn discard(&mut self, slot: usize) {
        if let Some(old) = self.weights.remove(&slot) {
            self.bytes -= old.descriptor.byte_size(1).expect("validated shared input");
        }
    }

    /// Logical bytes held on the device.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

struct Weight<B> {
    // Bit zero represents the most recent execution of this model.
    recent: u8,
    key: [u8; 16],
    descriptor: TensorDescriptor,
    buffer: Arc<B>,
}

impl<B> Weight<B> {
    fn matches(&self, key: &[u8; 16], descriptor: &TensorDescriptor) -> bool {
        self.key == *key && self.descriptor == *descriptor
    }
}

/// Values of a call that do not leave the device.
struct Resident<'a, B> {
    inputs: &'a [Option<Arc<B>>],
    outputs: &'a mut Vec<Arc<B>>,
    rows: usize,
    /// Fail instead of computing an operation on the CPU.
    device_only: bool,
}

/// A live replacement offered by the installed backend, in graph order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionCandidate {
    pub root: ValueId,
    pub name: &'static str,
    pub default_fused: bool,
}

// Only the cost-relevant state matters. Two different absent keys
// for one slot incur identical transfer costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JointWeight {
    Transient,
    Missing,
    Resident,
}

struct KeyedSearch<'s> {
    costs: &'s crate::JointCosts,
    mode: crate::JointSearch,
    weights: Vec<JointWeight>,
}

/// A priced host-output plan for a fixed batch. The exclusive session
/// borrow keeps the selected backend programs, budget and policy stable.
/// Input buffers and weight keys are supplied afresh on every execution.
pub struct PreparedRegions<'s, 'g, 'd, D: Device> {
    session: &'s mut DeviceSession<'d, D>,
    keyed: Option<KeyedSearch<'s>>,
    plan: Plan<'g>,
    rows: usize,
    budget: usize,
}

impl<D: Device> PreparedRegions<'_, '_, '_, D> {
    /// Joint search diagnostics, absent for independently priced regions.
    pub fn joint_stats(&self) -> Option<crate::JointStats> {
        self.plan.joint.as_ref().map(|(_, stats)| *stats)
    }
    pub fn resources(&self) -> super::DeviceResources {
        self.session.resources()
    }
    pub fn profile(&self) -> &[OpProfile] {
        self.session.profile()
    }

    pub fn execute(
        &mut self,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        if self.keyed.is_none()
            && self.plan.joint.is_some()
            && cache_keys.iter().any(Option::is_some)
        {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "joint plans require unkeyed inputs",
            ));
        }
        let graph = self.plan.graph;
        self.session.begin_host(self.budget);
        self.session.finish(self.budget, |s| {
            if check_outputs(graph, outputs)? != self.rows {
                return Err(TensorError::new(
                    ErrorCode::RowCountMismatch,
                    "output rows changed after preparation",
                ));
            }
            check_inputs::<()>(graph, inputs, &[], self.rows)?;
            if !declared_inputs(graph, inputs) {
                return Err(TensorError::new(
                    ErrorCode::InputMismatch,
                    "input cardinality changed after preparation",
                ));
            }
            if let Some(search) = &mut self.keyed {
                let weights = s.joint_weights(graph, inputs, cache_keys, self.budget);
                if weights != search.weights {
                    self.plan = s
                        .joint_plan(
                            graph,
                            inputs,
                            self.rows,
                            self.budget,
                            search.costs,
                            search.mode,
                            &weights,
                        )?
                        .ok_or_else(|| {
                            TensorError::new(
                                ErrorCode::InputMismatch,
                                "missing joint costs after weight residency changed",
                            )
                        })?;
                    search.weights = weights;
                }
            }
            s.run_plan(
                &self.plan,
                inputs,
                cache_keys,
                outputs,
                None,
                self.rows,
                self.budget,
                false,
                None,
                None,
            )
        })
    }
}

fn declared_inputs(graph: &ResolvedGraph<'_>, inputs: &[TensorBatch<'_>]) -> bool {
    let ir = graph.graph();
    ir.inputs()
        .iter()
        .zip(inputs)
        .all(|(&v, input)| input.is_constant == (ir.cardinality(v) == Cardinality::Shared))
}

/// Fetch an immutable input when the plan first needs it on the GPU.
pub type ReservedInputLoader<'a, D> = dyn FnMut(
        &mut D,
        usize,
        BufferView<'_>,
    ) -> Result<Option<(Arc<<D as Device>::Buffer>, usize)>, TensorError>
    + 'a;

/// Keep immutable shared graph inputs on one device across synchronous calls.
/// The exclusive borrow binds all retained buffers to their original device.
/// Drop the session or call [Self::clear] to release them.
pub struct DeviceSession<'d, D: Device> {
    device: &'d mut D,
    shared_aliases: Option<Vec<(ValueId, ValueId)>>,
    reserved_inputs: Vec<Option<Arc<D::Buffer>>>,
    pub(crate) query: Option<Arc<crate::query::Signal>>,
    fusion: Option<Box<dyn Fusion<D> + 'd>>,
    pipeline: bool,
    scan_dispatches: u64,
    unified: bool,
    replay_policy: Option<bool>,
    binary_upload: Option<pipeline::BinaryUpload>,
    replay: Option<&'d mut PlanCache>,
    cache: DeviceCache<D::Buffer>,
    // Shift on first execution in a frequency-tracked callback, then zero.
    pub(super) age: Option<u32>,
    pub(super) budget_limit: usize,
    profile: Option<Vec<OpProfile>>,
    costs: Option<Arc<super::CostModel>>,
    choice: Option<FusionChoice>,
    resources: super::DeviceResources,
    host_inputs: std::collections::BTreeSet<usize>,
    branch_overlap: bool,
    branch_costs: Option<Arc<super::CostModel>>,
    tile_overlap: bool,
    prefetch_limit: usize,
    input_prefetch_limit: usize,
    matmul_tiling: bool,
    policy_tiles: bool,
    k_tiling: bool,
    tile_pipeline: bool,
    k_pipeline: Option<bool>,
    worker: crate::worker::Worker,
}

impl<'d, D: Device> DeviceSession<'d, D> {
    pub fn new(device: &'d mut D) -> Self {
        Self::with_cache(device, DeviceCache::default())
    }

    /// Continue with the inputs that [Self::into_cache] returned. They must
    /// come from a session of the same device.
    pub fn with_cache(device: &'d mut D, cache: DeviceCache<D::Buffer>) -> Self {
        Self {
            device,
            fusion: None,
            pipeline: false,
            scan_dispatches: 0,
            unified: false,
            replay_policy: None,
            binary_upload: None,
            replay: None,
            shared_aliases: None,
            reserved_inputs: Vec::new(),
            query: None,
            cache,
            age: None,
            budget_limit: usize::MAX,
            profile: None,
            costs: None,
            choice: None,
            resources: Default::default(),
            host_inputs: Default::default(),
            branch_overlap: false,
            branch_costs: None,
            tile_overlap: false,
            prefetch_limit: 0,
            input_prefetch_limit: 0,
            matmul_tiling: false,
            policy_tiles: false,
            k_tiling: false,
            tile_pipeline: false,
            k_pipeline: None,
            worker: Default::default(),
        }
    }

    /// End the session and keep its shared inputs on the device.
    pub fn into_cache(self) -> DeviceCache<D::Buffer> {
        self.cache
    }

    /// Enable calibrated placement for ordinary host-output calls. Passing
    /// None restores capacity-based placement. Resident calls and graphs
    /// with forced host inputs or missing measurements use ordinary placement.
    pub fn set_cost_model(&mut self, model: Option<Arc<super::CostModel>>) {
        self.costs = model;
    }

    /// Install a calibrated policy before executing a graph. A separate
    /// policy removes the current fusion provider. Ordinary planning still
    /// checks kernel eligibility and the live budget.
    pub fn set_execution_policy(&mut self, policy: crate::ExecutionPolicy) {
        self.policy_tiles = policy.partition == crate::Partition::Tiles;
        self.matmul_tiling = self.policy_tiles;
        self.k_tiling = policy.partition == crate::Partition::Stream;
        if !policy.fusion {
            self.fusion = None;
        }
        self.allow_execution_replay(policy.replay);
    }

    /// Configure region replay for this session while retaining backend caches.
    pub fn allow_execution_replay(&mut self, replay: bool) {
        self.replay_policy = Some(replay);
        if replay && !self.device.region_replay_enabled() {
            self.device.enable_automatic_replay();
        }
    }

    /// Preferred whole-graph variant for the last successful call.
    /// None means no matching calibration. Kernel eligibility still applies.
    pub fn fusion_choice(&self) -> Option<FusionChoice> {
        self.choice
    }

    /// Install optional replacement kernels for subsequent executions.
    pub fn set_fusion(&mut self, fusion: impl Fusion<D> + 'd) {
        self.replay = None;
        self.fusion = Some(Box::new(fusion));
    }

    /// Reuse structural plans across sessions with the same device and
    /// fixed fusion policy. Use a separate cache for each provider and reset
    /// it when changing policy. Calibrated and host-pinned plans bypass it.
    pub fn set_plan_cache(&mut self, cache: &'d mut PlanCache) {
        self.replay = Some(cache);
    }

    /// Keep these graph input positions on the host on subsequent calls.
    /// Consumers of their storage run on CPU. Other nodes remain eligible
    /// for device placement. An empty iterator restores automatic placement.
    pub fn set_host_inputs(&mut self, inputs: impl IntoIterator<Item = usize>) {
        self.host_inputs = inputs.into_iter().collect();
        for index in &self.host_inputs {
            self.cache.discard(*index);
        }
    }

    /// Allow independent device and CPU branches to overlap on host-output
    /// calls. Off by default. The scheduler keeps placement decisions and
    /// checks candidate orders against graph-order traffic under pressure.
    /// Profiling and resident calls always retain graph order.
    pub fn set_branch_overlap(&mut self, enabled: bool) {
        self.branch_overlap = enabled;
    }

    /// Rank ready branches by their remaining compute and transfer path.
    /// Used only with branch overlap enabled. This calibration affects
    /// scheduling alone, leaving the device assignment unchanged. Missing
    /// operator samples retain the ordinary branch order.
    pub fn set_branch_cost_model(&mut self, costs: Option<Arc<super::CostModel>>) {
        self.branch_costs = costs;
    }

    /// With branch overlap enabled, let a scoped CPU worker consume the
    /// terminal host region of a row tile while the next tile runs on the
    /// device. Other graphs retain ordinary streaming. Off by default.
    pub fn set_tile_overlap(&mut self, enabled: bool) {
        self.tile_overlap = enabled;
    }

    /// Stage host inputs for the next device operation on a separate
    /// queue. The limit bounds early upload bytes per step independently
    /// of pinned readback storage. Zero disables input prefetch (the default).
    pub fn set_input_prefetch_limit(&mut self, bytes: usize) {
        self.input_prefetch_limit = bytes;
    }

    /// Enable early device-to-host transfers for CPU edges during branch
    /// overlap. Zero (default) disables prefetch. The backend may decline.
    pub fn set_prefetch_limit(&mut self, host_bytes: usize) {
        self.prefetch_limit = host_bytes;
    }

    /// Try row and column tiles for oversized Float32 or Float64 × shared matrix
    /// products on host-output calls. Disabled by default. Tiles use only
    /// free capacity and never evict other live buffers.
    pub fn set_matmul_tiling(&mut self, enabled: bool) {
        self.matmul_tiling = enabled;
    }

    /// Stream Float32 rows with shared Float32, Int8 or Q8_0 weights along K,
    /// Float64 rows with Float64 weights, or matching plain integer operands, optionally splitting
    /// rows and columns too. Takes precedence over
    /// M/N tiling. Off by default. Requires host-backed execution.
    pub fn set_k_tiling(&mut self, enabled: bool) {
        self.k_tiling = enabled;
    }

    /// Override automatic K panel selection with a fixed preference.
    /// Requires set_k_tiling(true). Independent of M/N pipelining because
    /// the extra host staging can dominate short products.
    pub fn set_k_pipeline(&mut self, enabled: bool) {
        self.k_pipeline = Some(enabled);
    }

    /// Restore the default. A calibrated cost model selects K pipelining,
    /// otherwise K panels are uploaded synchronously.
    pub fn set_k_pipeline_auto(&mut self) {
        self.k_pipeline = None;
    }

    /// Allow the backend to overlap transfers and computation for tiled
    /// MatMul. Requires set_matmul_tiling(true). Off by default.
    pub fn set_tile_pipeline(&mut self, enabled: bool) {
        self.tile_pipeline = enabled;
    }

    /// Enable per-operation wall-clock sampling for subsequent calls.
    /// Disabled by default. Only the latest successful call is retained.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profile = enabled.then(Vec::new);
    }

    pub fn profile(&self) -> &[OpProfile] {
        self.profile.as_deref().unwrap_or_default()
    }

    /// Logical peak and pressure transfers for the last successful call.
    /// Reset on an empty call or error.
    pub fn resources(&self) -> super::DeviceResources {
        self.resources
    }

    /// Host resources for shared MatMul calls.
    pub fn worker_stats(&self) -> crate::WorkerStats {
        self.worker.stats
    }

    /// Inspect backend statistics without replacing the device.
    pub fn device(&self) -> &D {
        self.device
    }

    /// Borrow an immutable cached graph input by slot. The next execution
    /// or placement change may evict it or replace its storage.
    pub fn cached_input(&self, slot: usize) -> Option<&D::Buffer> {
        self.cache.weights.get(&slot).map(|w| &*w.buffer)
    }

    /// Logical bytes held between calls.
    pub fn cached_bytes(&self) -> usize {
        self.cache.bytes
    }

    pub fn clear(&mut self) {
        self.worker = Default::default();
        self.cache.weights.clear();
        self.cache.bytes = 0;
    }

    /// Discover maximal replacements by walking back from all exports.
    /// Probe the fused variant even where the default shape rule declines it.
    /// Dead, absorbed and over-budget replacements are omitted.
    pub fn fusion_candidates(
        &self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
    ) -> Result<Vec<FusionCandidate>, TensorError> {
        check_inputs::<()>(graph, inputs, &[], rows)?;
        let budget = budget.min(self.budget_limit);
        let Some(fusion) = &self.fusion else {
            return Ok(Vec::new());
        };
        if budget == 0
            || rows == 0
            || !self.host_inputs.is_empty()
            || !declared_inputs(graph, inputs)
        {
            return Ok(Vec::new());
        }
        let mut plan = Plan::new(graph, rows, inputs, self.device.converts_matrices())?;
        plan.fuse(budget, |id| fusion.select_region(graph, id, rows, true));
        Ok(graph
            .graph()
            .nodes()
            .filter_map(|(root, _)| {
                let spec = plan.fused[root.index()].as_ref()?;
                let normal = if rows == 1 {
                    fusion.select(graph, root)
                } else {
                    fusion.select_batch(graph, root, rows)
                };
                let default_fused =
                    normal.is_some_and(|r| r.name == spec.name && r.inputs == spec.inputs);
                Some(FusionCandidate {
                    root,
                    name: spec.name,
                    default_fused,
                })
            })
            .collect())
    }

    /// Joint placement and fusion for serial, unkeyed host calls. Supply
    /// transfer prices through set_cost_model. None requests ordinary
    /// execution when the graph, costs or session policy are unsupported.
    pub fn prepare_joint<'s, 'g>(
        &'s mut self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
        costs: &crate::JointCosts,
        mode: crate::JointSearch,
    ) -> Result<Option<PreparedRegions<'s, 'g, 'd, D>>, TensorError> {
        let budget = budget.min(self.budget_limit);
        let Some(plan) = self.joint_plan(graph, inputs, rows, budget, costs, mode, &[])? else {
            return Ok(None);
        };
        Ok(Some(PreparedRegions {
            session: self,
            keyed: None,
            plan,
            rows,
            budget,
        }))
    }

    /// Price shared immutable weights using the same slot, key and descriptor
    /// contract as [Self::execute]. On reuse the prepared plan refreshes when
    /// a slot changes between transient, absent and resident.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_joint_keyed<'s, 'g>(
        &'s mut self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        rows: usize,
        budget: usize,
        costs: &'s crate::JointCosts,
        mode: crate::JointSearch,
    ) -> Result<Option<PreparedRegions<'s, 'g, 'd, D>>, TensorError> {
        let budget = budget.min(self.budget_limit);
        let weights = self.joint_weights(graph, inputs, keys, budget);
        let Some(plan) = self.joint_plan(graph, inputs, rows, budget, costs, mode, &weights)?
        else {
            return Ok(None);
        };
        Ok(Some(PreparedRegions {
            session: self,
            keyed: Some(KeyedSearch {
                costs,
                mode,
                weights,
            }),
            plan,
            rows,
            budget,
        }))
    }

    fn joint_weights(
        &self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        budget: usize,
    ) -> Vec<JointWeight> {
        let ir = graph.graph();
        ir.inputs()
            .iter()
            .zip(inputs)
            .enumerate()
            .map(|(index, (&id, x))| {
                let Some(Some(key)) = keys.get(index) else {
                    return JointWeight::Transient;
                };
                if !ir.is_required(id) || ir.cardinality(id) != Cardinality::Shared {
                    return JointWeight::Transient;
                }
                // begin_host drops the entire cache on a budget reduction.
                if self.cache.bytes <= budget
                    && self
                        .cache
                        .weights
                        .get(&index)
                        .is_some_and(|old| old.matches(key, &x.descriptor))
                {
                    JointWeight::Resident
                } else {
                    JointWeight::Missing
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn joint_plan<'g>(
        &self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
        costs: &crate::JointCosts,
        mode: crate::JointSearch,
        weights: &[JointWeight],
    ) -> Result<Option<Plan<'g>>, TensorError> {
        check_inputs::<()>(graph, inputs, &[], rows)?;
        let (Some(model), Some(fusion)) = (&self.costs, &self.fusion) else {
            return Ok(None);
        };
        if budget == 0
            || rows == 0
            || !self.host_inputs.is_empty()
            || self.branch_overlap
            || self.matmul_tiling
            || self.k_tiling
            || self.shared_aliases.is_some()
            || self.input_prefetch_limit > 0
            || !declared_inputs(graph, inputs)
            || !costs.matches(graph, rows)
        {
            return Ok(None);
        }
        let base = Plan::new(graph, rows, inputs, self.device.converts_matrices())?;
        costs.search(
            base,
            inputs,
            self.device,
            &**fusion,
            model,
            budget,
            mode,
            weights,
        )
    }

    /// Resolve calibrated region choices and liveness once. None means
    /// the usual execute path should be used for this shape or policy.
    pub fn prepare_regions<'s, 'g>(
        &'s mut self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
    ) -> Result<Option<PreparedRegions<'s, 'g, 'd, D>>, TensorError> {
        check_inputs::<()>(graph, inputs, &[], rows)?;
        let budget = budget.min(self.budget_limit);
        let Some(regions) = self.region_choices(graph, inputs, rows, budget) else {
            return Ok(None);
        };
        if rows == 0 {
            return Ok(None);
        }
        let plan = self.build_plan(graph, inputs, rows, budget, false, Some(regions), None)?;
        Ok(Some(PreparedRegions {
            session: self,
            keyed: None,
            plan,
            rows,
            budget,
        }))
    }

    fn region_choices(
        &self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
    ) -> Option<&std::collections::BTreeMap<usize, bool>> {
        let model = self.costs.as_ref()?;
        if budget == 0
            || !self.host_inputs.is_empty()
            || self.fusion.is_none()
            || !declared_inputs(graph, inputs)
        {
            return None;
        }
        model.regions(graph, rows)
    }

    fn begin_host(&mut self, budget: usize) {
        if let Some(profile) = &mut self.profile {
            profile.clear();
        }
        if budget == 0 || self.cache.bytes > budget {
            self.clear();
        }
    }

    /// Like [execute_on], with content keys in graph input order.
    /// Supply a stable key only for immutable shared inputs. Equal keys must
    /// identify identical bytes across calls, including across graphs. Change
    /// the key whenever data changes. Missing keys and per-row inputs are
    /// never cached. Reuse also requires the same slot, shape and dtype.
    ///
    /// The budget includes retained buffers. A smaller budget that cannot
    /// hold the cache clears it before execution. Errors clear the cache.
    pub fn execute(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
    ) -> Result<(), TensorError> {
        let budget = budget.min(self.budget_limit);
        self.begin_host(budget);
        self.finish(budget, |session| {
            session.run(graph, inputs, cache_keys, outputs, None, budget, None)
        })
    }

    /// Execute with initialized immutable shared inputs already reserved by
    /// the caller. Host copies remain available for CPU execution.
    ///
    /// # Safety
    /// Each buffer must be fully initialized, match the corresponding input
    /// descriptor and remain accessible from this device until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_with_reserved_inputs(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
        reserved: Vec<Option<Arc<D::Buffer>>>,
    ) -> Result<(), TensorError> {
        // SAFETY: forwarded from the caller.
        unsafe {
            self.execute_with_shared_loader(
                graph, inputs, cache_keys, outputs, budget, reserved, None,
            )
        }
    }

    /// Execute with resident shared inputs and an optional demand loader.
    ///
    /// # Safety
    /// The same requirements as execute_with_reserved_inputs apply to both
    /// prebound buffers and every buffer returned by the loader.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_with_shared_loader(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
        reserved: Vec<Option<Arc<D::Buffer>>>,
        loader: Option<&mut ReservedInputLoader<'_, D>>,
    ) -> Result<(), TensorError> {
        if reserved.is_empty() && loader.is_none() {
            return self.execute(graph, inputs, cache_keys, outputs, budget);
        }
        if (!reserved.is_empty() && reserved.len() != inputs.len())
            || reserved.iter().enumerate().any(|(slot, buffer)| {
                buffer.is_some()
                    && graph.graph().inputs().get(slot).is_none_or(|&id| {
                        graph.graph().cardinality(id) != Cardinality::Shared
                            || !graph.graph().is_required(id)
                    })
            })
        {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "invalid reserved input slots",
            ));
        }
        self.reserved_inputs = reserved;
        let budget = budget.min(self.budget_limit);
        self.begin_host(budget);
        let result = self.finish(budget, |session| {
            session.run(graph, inputs, cache_keys, outputs, None, budget, loader)
        });
        self.reserved_inputs.clear();
        result
    }

    /// Like [Self::execute], for one row, with values that stay on the device.
    ///
    /// A buffer in `on_device`, which follows the graph inputs, replaces the
    /// data of that input. It must be from this device and have the elements
    /// that the descriptor of the input declares. Returns a buffer for each
    /// output. They are not part of the budget, and can be the inputs of
    /// later calls.
    pub fn execute_resident(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        on_device: &[Option<Arc<D::Buffer>>],
        cache_keys: &[Option<[u8; 16]>],
        budget: usize,
    ) -> Result<Vec<Arc<D::Buffer>>, TensorError> {
        let budget = budget.min(self.budget_limit);
        if let Some(profile) = &mut self.profile {
            profile.clear();
        }
        if self.cache.bytes > budget {
            self.clear();
        }
        self.run_resident(graph, inputs, on_device, cache_keys, (1, false), budget)
    }

    /// Like [Self::execute_resident], for `rows` rows, and without the CPU: an
    /// operation that the device does not support or has no memory for is an
    /// error. An output has the tensors of all rows, one after another.
    pub fn execute_batch_resident(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        on_device: &[Option<Arc<D::Buffer>>],
        cache_keys: &[Option<[u8; 16]>],
        rows: usize,
        budget: usize,
    ) -> Result<Vec<Arc<D::Buffer>>, TensorError> {
        let ir = graph.graph();
        if let Some(id) =
            (ir.outputs().iter()).find(|&&id| ir.cardinality(id) == Cardinality::Shared)
        {
            return Err(internal(
                *id,
                "is an output that does not depend on the rows",
            ));
        }
        let budget = budget.min(self.budget_limit);
        if let Some(profile) = &mut self.profile {
            profile.clear();
        }
        if !self.unified && self.cache.bytes > budget {
            self.clear();
        }
        self.run_resident(graph, inputs, on_device, cache_keys, (rows, true), budget)
    }

    fn run_resident(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        on_device: &[Option<Arc<D::Buffer>>],
        cache_keys: &[Option<[u8; 16]>],
        (rows, device_only): (usize, bool),
        budget: usize,
    ) -> Result<Vec<Arc<D::Buffer>>, TensorError> {
        let mut outputs = Vec::new();
        self.finish(budget, |session| {
            let resident = Resident {
                inputs: on_device,
                outputs: &mut outputs,
                rows,
                device_only,
            };
            session.run(
                graph,
                inputs,
                cache_keys,
                &mut [],
                Some(resident),
                budget,
                None,
            )
        })?;
        Ok(outputs)
    }

    fn finish(
        &mut self,
        budget: usize,
        run: impl FnOnce(&mut Self) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        self.choice = None;
        self.resources = Default::default();
        let result = run(self);
        if result.is_err() {
            self.device.discard_region();
        }
        // Also drain after a failed submission. Keep the first error and
        // invalidate cached weights on a deferred execution failure.
        let result = if budget > 0
            && self.profile.is_none()
            && !(self.pipeline && self.device.supports_resident_queue())
        {
            result.and(self.device.finish())
        } else {
            result
        };
        if result.is_err() {
            self.choice = None;
            self.resources = Default::default();
            if let Some(profile) = &mut self.profile {
                profile.clear();
            }
            self.clear();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        resident: Option<Resident<'_, D::Buffer>>,
        budget: usize,
        loader: Option<&mut ReservedInputLoader<'_, D>>,
    ) -> Result<(), TensorError> {
        if budget == 0 && self.profile.is_none() && resident.is_none() {
            return super::execute(graph, inputs, outputs);
        }
        let on_device = resident
            .as_ref()
            .map_or(&[][..], |resident| resident.inputs);
        let rows = match &resident {
            Some(resident) => resident.rows,
            None => check_outputs(graph, outputs)?,
        };
        check_inputs(graph, inputs, on_device, rows)?;
        if rows == 0 {
            return Ok(());
        }

        let ir = graph.graph();
        let regions = if resident.is_none() {
            self.region_choices(graph, inputs, rows, budget)
        } else {
            None
        };
        let choice = if regions.is_none()
            && budget > 0
            && resident.is_none()
            && self.host_inputs.is_empty()
            && self.fusion.is_some()
            && let Some(model) = &self.costs
        {
            model.fusion_choice(graph, inputs, budget, |i| {
                self.cache.weights.get(&i).is_some_and(|w| {
                    cache_keys.get(i) == Some(&Some(w.key)) && w.descriptor == inputs[i].descriptor
                })
            })
        } else {
            None
        };
        let cpu = choice == Some(FusionChoice::Cpu);
        // For a calibrated host call, avoid building GPU liveness and eviction
        // state if the cache can pass through unchanged. Keep the regular path
        // for stale entries, pool frequency accounting and per-op profiling.
        if cpu
            && self.profile.is_none()
            && self.age.is_none()
            && self.cache.weights.iter().all(|(&i, w)| {
                ir.inputs().get(i).is_some_and(|&v| {
                    ir.is_required(v)
                        && ir.cardinality(v) == Cardinality::Shared
                        && cache_keys.get(i) == Some(&Some(w.key))
                        && w.descriptor == inputs[i].descriptor
                })
            })
        {
            self.choice = choice;
            self.resources.peak_bytes = self.cache.bytes;
            self.resources.matched_weight_bytes = self.cache.bytes;
            self.resources.cost_placed = true;
            self.resources.cpu_steps = ir
                .nodes()
                .filter(|(id, node)| ir.is_required(*id) && !matches!(node, Node::Input { .. }))
                .count();
            return super::execute(graph, inputs, outputs);
        }
        let mode = replay::Mode {
            graph: ir.identity(),
            rows,
            // Resident placement runs again on every call. Positive
            // budgets can reuse a plan within its fusion decision interval.
            budget: if self.pipeline {
                usize::from(budget > 0)
            } else {
                budget
            },
            resident: resident.is_some(),
            converts: self.device.converts_matrices(),
            fused: self.fusion.is_some(),
        };
        let cacheable = self.replay.is_some()
            && self.costs.is_none()
            && self.host_inputs.is_empty()
            && self.shared_aliases.is_none()
            && regions.is_none()
            && choice.is_none();
        let mut signature = None;
        let mut plan = if cacheable {
            let start = self
                .replay
                .as_ref()
                .filter(|c| c.timing)
                .map(|_| Instant::now());
            let plan = match self
                .replay
                .as_mut()
                .and_then(|c| c.take(mode, inputs, budget))
            {
                Some((key, tables)) => {
                    signature = Some(key);
                    tables.bind(graph)
                }
                None => self.build_plan(graph, inputs, rows, budget, mode.resident, None, None)?,
            };
            if let Some(start) = start {
                self.replay.as_mut().unwrap().record_time(start);
            }
            plan
        } else {
            self.build_plan(graph, inputs, rows, budget, mode.resident, regions, choice)?
        };
        // Collapse equal immutable inputs and all their views before computing readers.
        if let Some(aliases) = &self.shared_aliases {
            for &(alias, source) in aliases {
                for owner in &mut plan.storage {
                    if *owner == alias {
                        *owner = source;
                    }
                }
                plan.last_use[source.index()] =
                    plan.last_use[source.index()].max(plan.last_use[alias.index()]);
            }
        }
        self.choice = choice;
        let result = self.run_plan(
            &plan, inputs, cache_keys, outputs, resident, rows, budget, false, None, loader,
        );
        if cacheable
            && result.is_ok()
            && let Some(cache) = self.replay.as_mut()
        {
            cache.store(mode, inputs, signature, plan.bind(()));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn build_plan<'g>(
        &self,
        graph: &'g ResolvedGraph<'g>,
        inputs: &[TensorBatch<'_>],
        rows: usize,
        budget: usize,
        resident: bool,
        regions: Option<&std::collections::BTreeMap<usize, bool>>,
        choice: Option<FusionChoice>,
    ) -> Result<Plan<'g>, TensorError> {
        let ir = graph.graph();
        let mut plan = Plan::new(graph, rows, inputs, self.device.converts_matrices())?;
        if resident {
            // The results stay where they are computed.
            plan.direct_output.fill(None);
            if self.pipeline && rows == 1 && self.device.supports_rank_one_scan() {
                scan::lower(&mut plan);
            }
        }
        let host_only = |owner: &ValueId| matches!(ir.node(*owner),Node::Input {index} if self.host_inputs.contains(index));
        if budget > 0
            && choice != Some(FusionChoice::Cpu)
            && let Some(fusion) = &self.fusion
        {
            plan.fuse(budget, |id| {
                let selected = if let Some(&fused) = regions.and_then(|r| r.get(&id.index())) {
                    fusion.select_region(graph, id, rows, fused)
                } else if let Some(choice) = choice {
                    fusion.select_priced(graph, id, rows, choice == FusionChoice::Fused)
                } else if rows == 1 {
                    fusion.select(graph, id)
                } else {
                    fusion.select_batch(graph, id, rows)
                };
                selected.filter(|spec| {
                    !regions.is_some_and(|r| crosses_region(ir, id, &spec.inputs, r))
                        && spec
                            .inputs
                            .iter()
                            .all(|v| v.index() < id.index() && !host_only(v))
                })
            });
        }
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_plan(
        &mut self,
        plan: &Plan<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        resident: Option<Resident<'_, D::Buffer>>,
        rows: usize,
        budget: usize,
        strict: bool,
        mut transfer: Option<&mut stream::Handoff<'_>>,
        mut loader: Option<&mut ReservedInputLoader<'_, D>>,
    ) -> Result<(), TensorError> {
        let graph = plan.graph;
        let ir = graph.graph();
        let cpu = self.choice == Some(FusionChoice::Cpu);
        let on_device = resident.as_ref().map_or(&[][..], |r| r.inputs);
        let device_only = strict || resident.as_ref().is_some_and(|r| r.device_only);
        let host_only = |owner: &ValueId| matches!(ir.node(*owner),Node::Input {index} if self.host_inputs.contains(index));
        let mut host = State::new(graph, inputs, &[], None, None, rows);
        host.is_on_device = on_device.iter().map(Option::is_some).collect();
        let mut pool = Pool::default();
        if let Some(tile) = &mut transfer {
            for result in tile.results.drain(..).flatten() {
                pool.put(result);
            }
        }
        let mut placement = Placement::new(ir, plan, budget);
        placement.query = self.query.clone();
        // Root storage has already been reserved across submissions. Local
        // slots are pinned aliases and cannot free bytes through eviction.
        let mut local_sizes;
        if self.unified || !self.reserved_inputs.is_empty() {
            local_sizes = plan.byte_len.clone();
            for (i, &id) in ir.inputs().iter().enumerate() {
                if self.reserved_inputs.get(i).is_some_and(Option::is_some)
                    || (self.unified
                        && (on_device.get(i).is_some_and(Option::is_some)
                            || self.cache.weights.contains_key(&i)))
                {
                    local_sizes[id.index()] = 0;
                    placement.pin(id);
                }
            }
            placement.set_sizes(&local_sizes);
        }
        for (&id, buffer) in ir.inputs().iter().zip(&self.reserved_inputs) {
            if let Some(buffer) = buffer {
                placement.insert_kept(id, buffer.clone());
                placement.stats.matched_weight_bytes += plan.byte_len[id.index()];
            }
        }
        let weight_key = |id: ValueId| {
            if cache_keys.is_empty() || ir.cardinality(id) != Cardinality::Shared {
                return None;
            }
            let Node::Input { index } = *ir.node(id) else {
                return None;
            };
            if self.reserved_inputs.get(index).is_some_and(Option::is_some) {
                return None;
            }
            cache_keys.get(index).copied().flatten()
        };
        let weights = || {
            ir.inputs()
                .iter()
                .copied()
                .enumerate()
                .take(cache_keys.len())
                .filter_map(|(index, id)| Some((id, index, weight_key(id)?)))
        };
        // Carry history across a validated slot only. A successful pool
        // callback counts once even when it executes multiple graphs.
        let mut recent = std::collections::BTreeMap::new();
        let age = self.age;
        self.age = age.map(|_| 0);
        for (id, index, key) in weights() {
            if ir.is_required(id)
                && let Some(old) = self.cache.weights.remove(&index)
                && old.matches(&key, &inputs[index].descriptor)
            {
                if let Some(shift) = age {
                    recent.insert(index, old.recent.checked_shl(shift).unwrap_or(0));
                }
                placement.stats.matched_weight_bytes += plan.byte_len[id.index()];
                placement.insert_kept(id, old.buffer);
                // The pool keeps its own reference until commit, so eviction
                // would not free any memory for another allocation.
                if self.shared_aliases.is_some() {
                    placement.pin(id);
                }
            }
        }
        for (&id, buffer) in ir.inputs().iter().zip(on_device) {
            let Some(buffer) = buffer.as_ref().filter(|_| ir.is_required(id)) else {
                continue;
            };
            if placement.has_room(id) {
                placement.insert_kept(id, buffer.clone());
            } else {
                let bytes = plan.byte_len[id.index()];
                let device = &mut *self.device;
                host.results[id.index()] = Some(Scratch::download(&mut pool, bytes, |data| {
                    device.download(buffer, data)
                })?);
            }
        }
        // Drop stale or unused entries before allocating anything. Only
        // weights still held by the shared pool are pinned against eviction.
        self.cache.weights.clear();
        self.cache.bytes = 0;
        let decisions = self
            .costs
            .as_ref()
            .filter(|_| {
                plan.joint.is_none()
                    && self.choice.is_none()
                    && budget > 0
                    && resident.is_none()
                    && self.host_inputs.is_empty()
            })
            .and_then(|model| {
                model.place(graph, plan, inputs, self.device, &placement, |v| {
                    weight_key(v).is_some()
                })
            });
        let host_step = |id: ValueId, reads: &[ValueId]| {
            cpu || budget == 0
                || plan.joint.as_ref().is_some_and(|(gpu, _)| !gpu[id.index()])
                || decisions.as_ref().is_some_and(|d| !d[id.index()])
                || (!self.host_inputs.is_empty() && reads.iter().any(host_only))
        };
        let classify =
            |id: ValueId, node: &Node, reads: &[ValueId]| -> Result<Option<usize>, TensorError> {
                if host_step(id, reads) {
                    return Ok(None);
                }
                if plan.fused.get(id.index()).is_some_and(Option::is_some) {
                    return Ok(Some(0));
                }
                kernel_workspace(self.device, plan, inputs, id, node, rows)
            };
        let mut prefetch = Vec::new();
        let schedule = if self.branch_overlap
            && !cpu
            && budget > 0
            && self.profile.is_none()
            && resident.is_none()
        {
            if self.prefetch_limit > 0 {
                prefetch.resize(plan.storage.len(), false);
            }
            placement.branch_order(
                plan,
                |v| weight_key(v).is_some(),
                &mut prefetch,
                transfer.as_ref().map_or(&[], |t| t.consumer),
                self.branch_costs
                    .as_deref()
                    .filter(|_| transfer.is_none() && !self.matmul_tiling && !self.k_tiling)
                    .and_then(|costs| {
                        super::placement::Prices::new(
                            plan,
                            costs,
                            self.input_prefetch_limit,
                            |id, node| {
                                let operands =
                                    operands_of(graph, plan, inputs, node.operands(), None);
                                costs.lookup(&operation(graph, id, &operands, rows).ok()?)
                            },
                        )
                    }),
                classify,
            )?
        } else {
            None
        };
        let uploads = if self.input_prefetch_limit > 0
            && budget > 0
            && !cpu
            && self.profile.is_none()
            && resident.is_none()
        {
            inputs::lookahead(plan, schedule.as_ref(), classify, &placement)?
        } else {
            Vec::new()
        };
        let device = &mut *self.device;
        // A region owns operands until launch. Charge last-use buffers
        // even after logical placement releases them, and close the region
        // before any operation that could observe or reuse that memory.
        let regions = self.replay_policy != Some(false)
            && device.region_replay_enabled()
            && self.profile.is_none()
            && schedule.is_none()
            && uploads.is_empty()
            && transfer.is_none()
            && self.binary_upload.is_none();
        // Standalone sessions have no pipeline owner to set the physical
        // pool limit. Respect changes to the session budget on each run.
        if regions && !self.pipeline {
            device.set_resident_pool_limit((budget != usize::MAX).then_some(budget));
        }
        let mut retained = 0usize;
        let mut staged = 0usize;
        let mut scheduled = schedule.as_ref().map(|s| s.order.iter());
        let mut loaded_reserved = std::collections::BTreeSet::new();
        placement.stats.cost_placed = decisions.is_some() || self.choice.is_some();
        for (position, original) in ir.nodes().enumerate() {
            if let Some(query) = &self.query {
                query.check()?;
            }
            let (id, node) = if let Some(ids) = &mut scheduled {
                let Some(&id) = ids.next() else { break };
                (id, ir.node(id))
            } else {
                original
            };
            if !ir.is_required(id) || plan.skip[id.index()] {
                continue;
            }
            let start = self.profile.is_some().then(Instant::now);
            let (mut uploaded, mut downloaded) = (0, 0);
            let reads = plan.reads(id, node);
            let fused = plan.fused.get(id.index()).and_then(Option::as_ref);
            let scan = fused.and_then(|_| plan.scans.iter().find(|&&(root, _, _)| root == id));
            let state_bytes = scan.map_or(0, |&(_, state, _)| plan.byte_len[state.index()]);
            let (selection, converted) =
                selection_of(plan, node).filter(|_| fused.is_none()).unzip();
            // Preserve repeated operands and aliases in kernel order. Placement
            // separately charges each distinct backing allocation once.
            let bindings = || {
                fused
                    .into_iter()
                    .flat_map(|f| f.inputs.iter().copied())
                    .chain(
                        selection.into_iter().flatten().chain(
                            node.operands()
                                .filter(|_| selection.is_none() && fused.is_none()),
                        ),
                    )
            };
            let operands = operands_of(graph, plan, inputs, bindings(), converted.flatten());
            let op = operation(graph, id, &operands, rows)?;
            let victims = if let Some(schedule) = &schedule {
                schedule.workspace[id.index()]
            } else if host_step(id, &reads) {
                None
            } else if fused.is_some() {
                Some(0)
            } else if selection.is_some() {
                device.selected_workspace(&op)
            } else {
                device.workspace(&op)
            }
            .and_then(|workspace| {
                placement
                    .victims(
                        &reads,
                        plan.byte_len[id.index()].checked_add(state_bytes)?,
                        workspace,
                        |owner| host.available(owner),
                    )
                    .map(|victims| (victims, workspace))
            });
            if staged != 0
                && (staged >= 32
                    || scan.is_some()
                    || victims
                        .as_ref()
                        .is_none_or(|(v, w)| !v.is_empty() || *w != 0)
                    || reads.iter().any(|&v| placement.get(v).is_none())
                    || retained.saturating_add(plan.byte_len[id.index()]) > placement.remaining())
            {
                device.flush_region()?;
                staged = 0;
                retained = 0;
            }
            let mut compute_elapsed = None;
            let mut on_device = victims.is_some();
            let mut shared_cpu_rows = 0;
            if let Some(tile) = transfer.as_ref().filter(|t| t.consumer[id.index()]) {
                // The CPU reader moves to the next stage. Its backing
                // allocation can leave the device after the last GPU read,
                // but the host copy must survive until the worker reads it.
                for &owner in &reads {
                    if !tile.consumer[owner.index()] {
                        downloaded += host.ensure(owner, plan, &mut pool, device, &placement)?;
                    }
                }
                on_device = false;
            } else if let Some(upload) = self.binary_upload.filter(|u| u.output == id) {
                if !placement.has_room(id) {
                    return Err(TensorError::new(
                        ErrorCode::ResourceExhausted,
                        "upload result exceeds budget",
                    ));
                }
                let other = placement
                    .get(upload.resident)
                    .ok_or_else(|| internal(id, "missing resident binary operand"))?;
                let data = host.operand(upload.source, plan, rows)?.data;
                uploaded += data.byte_len();
                let result = device.enqueue_binary_upload(&op, other, data, upload.first)?;
                // Only the result is inserted. No cache slot may point to
                // the overwritten upload under the source content key.
                placement.insert(id, Arc::new(result));
                on_device = true;
            } else if let Some((victims, workspace)) = victims {
                for owner in victims {
                    let spill = host.ensure(owner, plan, &mut pool, device, &placement)?;
                    downloaded += spill;
                    placement.evict(owner, spill);
                }
                for &owner in &reads {
                    if placement.get(owner).is_none() {
                        let data = host.operand(owner, plan, rows)?.data;
                        if let Node::Input { index } = *ir.node(owner)
                            && weight_key(owner).is_some()
                            && let Some(load) = loader.as_mut()
                            && let Some((buffer, sent)) = load(device, index, data)?
                        {
                            uploaded += sent;
                            placement.insert_kept(owner, buffer);
                            placement.pin(owner);
                            loaded_reserved.insert(index);
                            continue;
                        }
                        uploaded += data.byte_len();
                        let buffer = Arc::new(
                            if self.profile.is_none()
                                && matches!(ir.node(owner),Node::Input{index} if !inputs[*index].is_constant)
                            {
                                device.enqueue_input(data)?
                            } else {
                                device.upload(data)?
                            },
                        );
                        match weight_key(owner) {
                            Some(_) => placement.insert_kept(owner, buffer),
                            None => placement.insert(owner, buffer),
                        }
                    }
                }
                let get = |value| {
                    let input = plan.converted(value).unwrap_or(value);
                    placement
                        .get(plan.storage[input.index()])
                        .expect("resident operand")
                };
                let queued = if regions && scan.is_none() && workspace == 0 {
                    let args: Vec<_> = bindings().map(|v| Arc::clone(get(v))).collect();
                    if fused.is_some() {
                        self.fusion.as_ref().unwrap().stage_region(
                            device,
                            ir.identity(),
                            &op,
                            &args,
                        )?
                    } else {
                        device.stage_region(ir.identity(), &op, &args)?
                    }
                } else {
                    None
                };
                if let Some(buffer) = queued {
                    let _pins = hold(Space::Device, retained);
                    staged += 1;
                    placement.insert(id, buffer);
                    placement.account_workspace(retained);
                } else {
                    if staged != 0 {
                        device.flush_region()?;
                        staged = 0;
                        retained = 0;
                    }
                    let buffers: Vec<_> = bindings().map(|v| &**get(v)).collect();
                    let held = hold(Space::Device, plan.byte_len[id.index()] + workspace);
                    let kernel_start = start.map(|_| Instant::now());
                    let mut result = if let Some(&(_, state, shape)) = scan {
                        let offsets = std::array::from_fn(|i| op.operands[i].offset);
                        let (next, projections) = device.enqueue_scan(shape, &buffers, offsets)?;
                        placement.insert(state, Arc::new(next));
                        self.scan_dispatches += 1;
                        projections
                    } else if fused.is_some() {
                        let fusion = self.fusion.as_ref().unwrap();
                        if self.profile.is_some() {
                            fusion.compute(device, &op, &buffers)?
                        } else {
                            fusion.enqueue(device, &op, &buffers)?
                        }
                    } else if self.profile.is_some() {
                        device.compute(&op, &buffers)?
                    } else {
                        device.enqueue(&op, &buffers)?
                    };
                    compute_elapsed = kernel_start.map(|t| t.elapsed());
                    drop(held);
                    if prefetch.get(id.index()) == Some(&true)
                        && plan.byte_len[id.index()] <= self.prefetch_limit
                        && device.prefetch(&mut result, self.prefetch_limit)?
                    {
                        placement.stats.prefetched_bytes += plan.byte_len[id.index()];
                    }
                    if let Some(Some(next)) = uploads.get(id.index()) {
                        let mut free =
                            placement.remaining() - plan.byte_len[id.index()] - workspace;
                        let mut staging = self.input_prefetch_limit;
                        for &owner in &next.reads {
                            let Node::Input { index } = *ir.node(owner) else {
                                continue;
                            };
                            let bytes = plan.byte_len[owner.index()];
                            if placement.get(owner).is_some() || bytes == 0 || bytes > staging {
                                continue;
                            }
                            if bytes > free {
                                free += placement.make_input_room(
                                    next,
                                    bytes - free,
                                    id,
                                    &reads,
                                    position,
                                    |v| weight_key(v).is_some(),
                                    |v| host.available(v),
                                    plan,
                                );
                            }
                            if bytes <= free
                                && let Some(buffer) = device
                                    .prefetch_input(inputs[index].data, self.input_prefetch_limit)?
                            {
                                free -= bytes;
                                staging -= bytes;
                                uploaded += bytes;
                                placement.stats.prefetched_input_bytes += bytes;
                                if weight_key(owner).is_some() {
                                    placement.insert_kept(owner, Arc::new(buffer));
                                } else {
                                    placement.insert(owner, Arc::new(buffer));
                                }
                            }
                        }
                    }
                    placement.insert(id, Arc::new(result));
                    placement.account_workspace(workspace);
                }
            } else if device_only {
                return Err(TensorError::new(
                    ErrorCode::ResourceExhausted,
                    format!(
                        "the device has no kernel or no memory for {:?} with {rows} rows",
                        graph.node(id)
                    ),
                ));
            } else {
                for &owner in &reads {
                    downloaded += host.ensure(owner, plan, &mut pool, device, &placement)?;
                }
                let tiled = (self.matmul_tiling || self.k_tiling)
                    && resident.is_none()
                    && schedule.is_none()
                    && fused.is_none()
                    && selection.is_none()
                    && !cpu
                    && budget > 0
                    && !reads.iter().any(host_only)
                    && matches!(node, Node::MatMul { .. })
                    // A whole-product CPU decision can only be reconsidered
                    // when capacity ruled out the ordinary device product.
                    && (!host_step(id, &reads)
                        || (self.k_tiling && placement.room(&reads, plan.byte_len[id.index()], 0).is_none())
                        || device.workspace(&op).is_some_and(|w| {
                        placement.room(&reads, plan.byte_len[id.index()], w).is_none()
                    }));
                if tiled
                    && (self.k_tiling
                        || op.output.plain() == Some(tensor_engine_core::DType::Float64))
                    && let Node::MatMul { lhs, rhs } = *node
                    && let Some(p) = super::tiles::Contraction::plan(
                        device,
                        &op,
                        placement.remaining(),
                        self.k_tiling,
                    )
                {
                    let x = host.operand(lhs, plan, rows)?;
                    let w = host.operand(rhs, plan, rows)?;
                    let active = self.costs.as_ref().map(|model| model.enter_panels());
                    let sessions = active.as_ref().map_or(1, |v| v.0);
                    placement.stats.k_sessions = placement.stats.k_sessions.max(sessions);
                    let pipeline = self.k_pipeline.unwrap_or_else(|| {
                        self.costs.as_deref().is_some_and(|model| {
                            p.pipeline(model, sessions, device.k_pinned_capacity())
                        })
                    });
                    placement.stats.stream_steps += usize::from(p.splits_contraction());
                    let mut actual_peak = p.peak;
                    let run = |out: &mut [u8]| {
                        let (up, down, peak, used) = p.run(
                            device,
                            &op,
                            x.data,
                            super::tiles::Weights::Resident(w.data),
                            out,
                            pipeline,
                        )?;
                        placement.stats.k_pipelines += usize::from(used);
                        actual_peak = peak;
                        uploaded += up;
                        downloaded += down;
                        Ok(())
                    };
                    if let Some(index) = plan.direct_output[id.index()] {
                        let mut run = run;
                        run(outputs[index].data.overwrite_bytes()?)?;
                    } else {
                        host.results[id.index()] = Some(Scratch::download(
                            &mut pool,
                            plan.byte_len[id.index()],
                            run,
                        )?);
                    }
                    placement.account_workspace(actual_peak);
                    on_device = true;
                } else if tiled
                    && self.matmul_tiling
                    && let Node::MatMul { lhs, rhs } = *node
                    && let Some(tiles) = super::tiles::Tiles::plan(
                        device,
                        &op,
                        placement.remaining(),
                        self.costs.as_deref(),
                    )
                    && (!host_step(id, &reads)
                        || self.policy_tiles
                        || tiles
                            .ns
                            .zip(self.costs.as_ref().and_then(|m| m.cpu_ns(&op)))
                            .is_some_and(|(ns, cpu)| ns < u128::from(cpu)))
                {
                    let w = host.operand(rhs, plan, rows)?;
                    // Only a whole shared graph input has a stable identity.
                    let key = match *ir.node(rhs) {
                        Node::Input { index } => weight_key(rhs).map(|key| (index, key)),
                        _ => None,
                    };
                    let _in_flight = self.costs.as_ref().and_then(|m| {
                        m.enter_tiles((tiles.shape(), placement.remaining(), self.tile_pipeline))
                    });
                    let tiles = self
                        .costs
                        .as_deref()
                        .and_then(|model| {
                            tiles.split(
                                device,
                                &op,
                                placement.remaining(),
                                model,
                                self.tile_pipeline,
                                self.worker.readiness(key, &w.descriptor.shape),
                            )
                        })
                        .unwrap_or(tiles);
                    placement.stats.tile_steps += 1;
                    shared_cpu_rows = op.rows - tiles.shape().0;
                    let x = host.operand(lhs, plan, rows)?;
                    let bytes = plan.byte_len[id.index()];
                    let run = |out: &mut [u8]| {
                        uploaded += tiles.run(
                            device,
                            &op,
                            x.data,
                            w.data,
                            out,
                            self.tile_pipeline,
                            &mut self.worker,
                            key,
                        )?;
                        Ok(())
                    };
                    if let Some(index) = plan.direct_output[id.index()] {
                        let mut run = run;
                        run(outputs[index].data.overwrite_bytes()?)?;
                    } else {
                        let result = Scratch::download(&mut pool, bytes, run)?;
                        host.results[id.index()] = Some(result);
                    }
                    placement.account_workspace(tiles.peak);
                    downloaded += tiles.shape().0 * tiles.shape().2 * 4;
                    on_device = true;
                } else {
                    let kernel_start = start.map(|_| Instant::now());
                    host.compute_host(id, plan, &mut pool, outputs)?;
                    compute_elapsed = kernel_start.map(|t| t.elapsed());
                }
            }
            if let Some(query) = &self.query
                && !transfer.as_ref().is_some_and(|t| t.consumer[id.index()])
            {
                query.submitted();
            }
            placement.stats.fused_steps += usize::from(on_device && fused.is_some());
            placement.stats.gpu_steps += usize::from(on_device);
            placement.stats.cpu_steps += usize::from(!on_device);
            placement.stats.uploaded_bytes += uploaded;
            placement.stats.downloaded_bytes += downloaded;
            for owner in reads {
                if placement.consumed(owner, position) && plan.last_use[owner.index()] != usize::MAX
                {
                    // A finished weight has no next reader. Placement discards
                    // it first under pressure, before spilling live results.
                    if weight_key(owner).is_some() {
                        continue;
                    }
                    if placement.remove(owner).is_some() && staged != 0 {
                        retained += plan.byte_len[owner.index()];
                    }
                    if !transfer.as_ref().is_some_and(|t| t.boundary[owner.index()]) {
                        host.release(owner, &mut pool);
                    }
                }
            }
            if let (Some(start), Some(profile)) = (start, &mut self.profile) {
                profile.push(OpProfile {
                    compute_elapsed,
                    id,
                    selected: selection.is_some(),
                    kernel: if on_device && fused.is_none() {
                        device.last_kernel()
                    } else {
                        None
                    },
                    fused: fused.map(|f| f.name),
                    on_device,
                    shared_cpu_rows,
                    elapsed: start.elapsed(),
                    uploaded,
                    downloaded,
                });
            }
        }
        if staged != 0 {
            device.flush_region()?;
        }
        let mut copies = hold(Space::Device, 0);
        if let Some(resident) = resident {
            for &id in ir.outputs() {
                let owner = plan.storage[id.index()];
                let whole = host.descriptor(id)?.byte_size(rows)? == plan.byte_len[owner.index()];
                if self.unified {
                    let len = host.descriptor(id)?.byte_size(rows)?;
                    let shares = placement.get(owner).is_some_and(|b| {
                        whole
                            || plan.start[id.index()].is_some_and(|start| {
                                start
                                    .checked_add(len)
                                    .is_some_and(|end| device.shares_resident_slice(b, start..end))
                            })
                    });
                    if !shares {
                        let needed = copies
                            .bytes()
                            .checked_add(len)
                            .filter(|n| *n <= placement.remaining())
                            .ok_or_else(|| {
                                TensorError::new(
                                    ErrorCode::ResourceExhausted,
                                    "resident export exceeds remaining budget",
                                )
                            })?;
                        placement.account_workspace(needed);
                    }
                }
                let buffer = match placement.get(owner) {
                    Some(buffer) if whole => buffer.clone(),
                    _ => {
                        if let (Some(source), Some(start)) =
                            (placement.get(owner), plan.start[id.index()])
                        {
                            let len = plan.byte_len[id.index()];
                            let end = start
                                .checked_add(len)
                                .ok_or_else(|| internal(id, "slice range overflow"))?;
                            if let Some(slice) = device.resident_slice(source, start..end)? {
                                let value = match slice {
                                    ResidentSlice::View(buffer) => buffer,
                                    ResidentSlice::Copy(buffer) => {
                                        copies.resize(copies.bytes() + len);
                                        buffer
                                    }
                                };
                                resident.outputs.push(Arc::new(value));
                                continue;
                            }
                        }
                        // Host-only producers and devices without resident views.
                        let bytes = host.ensure(owner, plan, &mut pool, device, &placement)?;
                        placement.stats.downloaded_bytes += bytes;
                        let data = host.operand(id, plan, rows)?.data;
                        copies.resize(copies.bytes() + data.byte_len());
                        placement.stats.uploaded_bytes += data.byte_len();
                        Arc::new(device.upload(data)?)
                    }
                };
                resident.outputs.push(buffer);
            }
        }
        for &id in ir.outputs().iter().take(outputs.len()) {
            if let Some(query) = &self.query {
                query.check()?;
            }
            let owner = plan.storage[id.index()];
            let Some(buffer) = placement.get(owner) else {
                continue;
            };
            // Without a copy on the host, a result can go straight to its only
            // destination. A shared result is stored once, but its output has
            // a copy for every row.
            if let Some(position) = plan.direct_output[owner.index()]
                && !host.available(owner)
                && plan.byte_len[owner.index()] == outputs[position].data.byte_len()
            {
                device.download_output(buffer, &mut outputs[position].data)?;
                placement.stats.downloaded_bytes += plan.byte_len[owner.index()];
            } else {
                let bytes = host.ensure(owner, plan, &mut pool, device, &placement)?;
                placement.stats.downloaded_bytes += bytes;
            }
        }
        if !outputs.is_empty() {
            host.finish(plan, outputs)?;
        }
        for (id, index, key) in weights() {
            if loaded_reserved.contains(&index) {
                continue;
            }
            if let Some(buffer) = placement.remove(id) {
                self.cache.bytes += plan.byte_len[id.index()];
                self.cache.weights.insert(
                    index,
                    Weight {
                        recent: if age.is_some() {
                            recent.remove(&index).unwrap_or(0) | 1
                        } else {
                            0
                        },
                        key,
                        descriptor: inputs[index].descriptor.clone(),
                        buffer,
                    },
                );
            }
        }
        if let Some(tile) = transfer.take() {
            tile.results = host.results;
        }
        self.resources = placement.stats;
        Ok(())
    }
}

/// The left operand, the matrices and the indices of a product with selected
/// matrices, and how the matrices are used.
fn selection_of<'a>(
    plan: &'a Plan<'_>,
    node: &Node,
) -> Option<([ValueId; 3], Option<&'a TensorDescriptor>)> {
    match *node {
        Node::MatMul { lhs, rhs } => plan
            .selection(rhs)
            .map(|s| ([lhs, s.matrices, s.indices], s.converted)),
        _ => None,
    }
}

pub(super) fn operands_of<'a>(
    graph: &'a ResolvedGraph<'_>,
    plan: &Plan<'_>,
    inputs: &[TensorBatch<'_>],
    values: impl Iterator<Item = ValueId>,
    converted_indices: Option<&'a TensorDescriptor>,
) -> Vec<Operand<'a>> {
    let ir = graph.graph();
    let mut operands: Vec<_> = values
        .map(|value| {
            let converted = plan.converted(value);
            let input = converted.unwrap_or(value);
            let owner = plan.storage[input.index()];
            let is_constant = match *ir.node(owner) {
                Node::Input { index } => inputs[index].is_constant,
                _ => ir.cardinality(owner) == Cardinality::Shared,
            };
            Operand {
                descriptor: graph.descriptor(input).expect("resolved operand"),
                offset: plan.start[input.index()].unwrap_or(0),
                is_constant,
                is_converted: converted.is_some(),
            }
        })
        .collect();
    if let (Some(indices), [_, matrices, chosen]) = (converted_indices, &mut operands[..]) {
        matrices.is_converted = true;
        chosen.descriptor = indices;
    }
    operands
}

pub(super) fn operation<'a>(
    graph: &'a ResolvedGraph<'_>,
    id: ValueId,
    operands: &'a [Operand<'a>],
    rows: usize,
) -> Result<DeviceOp<'a>, TensorError> {
    let is_shared = graph.graph().cardinality(id) == Cardinality::Shared;
    Ok(DeviceOp {
        id,
        node: graph.node(id),
        operands,
        output: graph
            .descriptor(id)
            .ok_or_else(|| internal(id, "has no type"))?,
        rows: if is_shared { 1 } else { rows },
    })
}

/// How many of `rows` rows [DeviceSession::execute_batch_resident] can compute
/// at once, so that all values other than the shared inputs have `bytes` bytes
/// together. At least one, or None if `device` does not support an operation.
/// Only the types of `inputs` are used, and whether they are constant.
pub fn rows_per_batch<D: Device>(
    device: &D,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
    bytes: usize,
) -> Result<Option<usize>, TensorError> {
    let ir = graph.graph();
    let one = Plan::new(graph, 1, inputs, device.converts_matrices())?;
    let (mut shared, mut per_row) = (0usize, 0usize);
    for (id, node) in ir.nodes() {
        // Slices have a place of their own if there are several rows.
        let size = match ir.is_required(id) {
            true if one.is_in_place(id) => 0,
            true => one.byte_len[id.index()],
            false => 0,
        };
        match (ir.cardinality(id), node) {
            (Cardinality::Shared, Node::Input { .. }) => (),
            (Cardinality::Shared, _) => shared = shared.saturating_add(size),
            (Cardinality::PerRow, _) => per_row = per_row.saturating_add(size),
        }
    }
    let mut part = (bytes.saturating_sub(shared) / per_row.max(1)).clamp(1, rows.max(1));
    // The kernels limit the size of a call.
    while !supports(device, graph, inputs, part)? {
        if part == 1 {
            return Ok(None);
        }
        part /= 2;
    }
    Ok(Some(part))
}

fn kernel_workspace<D: Device>(
    device: &D,
    plan: &Plan<'_>,
    inputs: &[TensorBatch<'_>],
    id: ValueId,
    node: &Node,
    rows: usize,
) -> Result<Option<usize>, TensorError> {
    let graph = plan.graph;
    let (selection, converted) = selection_of(plan, node).unzip();
    let values = selection
        .into_iter()
        .flatten()
        .chain(node.operands().filter(|_| selection.is_none()));
    let operands = operands_of(graph, plan, inputs, values, converted.flatten());
    let op = operation(graph, id, &operands, rows)?;
    Ok(if selection.is_some() {
        device.selected_workspace(&op)
    } else {
        device.workspace(&op)
    })
}

fn supports<D: Device>(
    device: &D,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> Result<bool, TensorError> {
    let ir = graph.graph();
    let plan = Plan::new(graph, rows, inputs, device.converts_matrices())?;
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) || plan.skip[id.index()] {
            continue;
        }
        let workspace = kernel_workspace(device, &plan, inputs, id, node, rows)?;
        if workspace.is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

impl State<'_, '_> {
    fn available(&self, owner: ValueId) -> bool {
        let on_host = |index: usize| !self.is_on_device.get(index).is_some_and(|&is| is);
        matches!(*self.graph.graph().node(owner), Node::Input { index } if on_host(index))
            || self.results[owner.index()].is_some()
    }

    fn ensure<D: Device>(
        &mut self,
        owner: ValueId,
        plan: &Plan<'_>,
        pool: &mut Pool,
        device: &mut D,
        placement: &Placement<'_, Arc<D::Buffer>>,
    ) -> Result<usize, TensorError> {
        if !self.available(owner) {
            let buffer = placement
                .get(owner)
                .ok_or_else(|| internal(owner, "has no storage"))?;
            self.results[owner.index()] = Some(Scratch::download(
                pool,
                plan.byte_len[owner.index()],
                |bytes| device.download(buffer, bytes),
            )?);
            return Ok(plan.byte_len[owner.index()]);
        }
        Ok(0)
    }
}

// A downstream replacement must not swallow a separately calibrated root.
// Stop at the actual replacement inputs. Repeated paths in a DAG are common.
fn crosses_region(
    ir: &tensor_engine_ir::Graph,
    id: ValueId,
    inputs: &[ValueId],
    roots: &std::collections::BTreeMap<usize, bool>,
) -> bool {
    if roots.range(..id.index()).next().is_none() {
        return false;
    }
    let mut stack: Vec<_> = ir.node(id).operands().collect();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(v) = stack.pop() {
        if inputs.contains(&v) || !seen.insert(v.index()) {
            continue;
        }
        if roots.contains_key(&v.index()) {
            return true;
        }
        stack.extend(ir.node(v).operands());
    }
    false
}
