//! Synchronous execution with a single optional device and CPU fallback.
use super::{
    Plan, Pool, Scratch, State, check_inputs, check_outputs, internal, placement::Placement,
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tensor_engine_core::{
    BufferView, TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::{Cardinality, Node, ResolvedGraph, ValueId};

/// A logical operand within a possibly larger device buffer.
pub struct Operand<'a> {
    pub descriptor: &'a TensorDescriptor,
    /// Byte offset from the start of the buffer, including nested views.
    pub offset: usize,
    /// One stored tensor supplies every logical row.
    pub is_constant: bool,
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

/// Backend for [execute_on]. Calls are synchronous except for explicit
/// queue submission. Buffers own their allocations, including on error.
/// Treat inputs as immutable.
pub trait Device {
    type Buffer;

    /// Additional peak workspace in bytes, or None for an unsupported call.
    /// Check the shapes, types, offsets and constant operands here.
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize>;
    /// Opt into MatMul with an implicit axis-zero Gather. On acceptance
    /// `compute` receives three buffers in the order specified by DeviceOp.
    /// Validate indices and return IndexOutOfRange for invalid selections.
    fn selected_workspace(&self, _op: &DeviceOp<'_>) -> Option<usize> {
        None
    }
    /// Optional implementation name for the most recent successful compute.
    /// Queried only when profiling a non-fused device operation.
    fn last_kernel(&self) -> Option<&'static str> {
        None
    }
    /// Copy a whole storage allocation to the device.
    fn upload(&mut self, data: BufferView<'_>) -> Result<Self::Buffer, TensorError>;
    /// Copy the whole allocation into an equally sized host buffer.
    fn download(&mut self, buffer: &Self::Buffer, data: &mut [u8]) -> Result<(), TensorError>;
    /// Return a new dense buffer with the specified output shape and row count.
    /// Each input buffer is paired with the corresponding operand in `op`.
    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError>;

    /// Submit a computation in order. Backends that defer work must keep all
    /// allocations valid through their last queued use, even after drop.
    /// Downloads must wait for producers. Host transfers remain synchronous.
    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&Self::Buffer],
    ) -> Result<Self::Buffer, TensorError> {
        self.compute(op, inputs)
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
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement>;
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
    pub id: ValueId,
    pub selected: bool,
    /// Backend implementation, when reported by the device.
    pub kernel: Option<&'static str>,
    pub fused: Option<&'static str>,
    pub on_device: bool,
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
    /// Logical bytes held on the device.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

struct Weight<B> {
    key: [u8; 16],
    descriptor: TensorDescriptor,
    buffer: Arc<B>,
}

/// Values of a call that do not leave the device.
struct Resident<'a, B> {
    inputs: &'a [Option<Arc<B>>],
    outputs: &'a mut Vec<Arc<B>>,
}

/// Keep immutable shared graph inputs on one device across synchronous calls.
/// The exclusive borrow binds all retained buffers to their original device.
/// Drop the session or call [Self::clear] to release them.
pub struct DeviceSession<'d, D: Device> {
    device: &'d mut D,
    fusion: Option<Box<dyn Fusion<D> + 'd>>,
    cache: DeviceCache<D::Buffer>,
    profile: Option<Vec<OpProfile>>,
    costs: Option<Arc<super::CostModel>>,
    resources: super::DeviceResources,
    host_inputs: std::collections::BTreeSet<usize>,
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
            cache,
            profile: None,
            costs: None,
            resources: Default::default(),
            host_inputs: Default::default(),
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

    /// Install optional single-row kernels for subsequent executions.
    pub fn set_fusion(&mut self, fusion: impl Fusion<D> + 'd) {
        self.fusion = Some(Box::new(fusion));
    }

    /// Keep these graph input positions on the host on subsequent calls.
    /// Consumers of their storage run on CPU. Other nodes remain eligible
    /// for device placement. An empty iterator restores automatic placement.
    pub fn set_host_inputs(&mut self, inputs: impl IntoIterator<Item = usize>) {
        self.host_inputs = inputs.into_iter().collect();
        for index in &self.host_inputs {
            if let Some(old) = self.cache.weights.remove(index) {
                self.cache.bytes -= old.descriptor.byte_size(1).expect("validated shared input");
            }
        }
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
        self.cache.weights.clear();
        self.cache.bytes = 0;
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
        if let Some(profile) = &mut self.profile {
            profile.clear();
        }
        if budget == 0 || self.cache.bytes > budget {
            self.clear();
        }
        self.finish(budget, |session| {
            session.run(graph, inputs, cache_keys, outputs, None, budget)
        })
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
        if let Some(profile) = &mut self.profile {
            profile.clear();
        }
        if self.cache.bytes > budget {
            self.clear();
        }
        let mut outputs = Vec::new();
        self.finish(budget, |session| {
            let resident = Resident {
                inputs: on_device,
                outputs: &mut outputs,
            };
            session.run(graph, inputs, cache_keys, &mut [], Some(resident), budget)
        })?;
        Ok(outputs)
    }

    fn finish(
        &mut self,
        budget: usize,
        run: impl FnOnce(&mut Self) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        self.resources = Default::default();
        let result = run(self);
        // Also drain after a failed submission. Keep the first error and
        // invalidate cached weights on a deferred execution failure.
        let result = if budget > 0 && self.profile.is_none() {
            result.and(self.device.finish())
        } else {
            result
        };
        if result.is_err() {
            self.resources = Default::default();
            if let Some(profile) = &mut self.profile {
                profile.clear();
            }
            self.clear();
        }
        result
    }

    fn run(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        resident: Option<Resident<'_, D::Buffer>>,
        budget: usize,
    ) -> Result<(), TensorError> {
        if budget == 0 && self.profile.is_none() && resident.is_none() {
            return super::execute(graph, inputs, outputs);
        }
        let on_device = resident
            .as_ref()
            .map_or(&[][..], |resident| resident.inputs);
        let rows = match resident {
            Some(_) => 1,
            None => check_outputs(graph, outputs)?,
        };
        check_inputs(graph, inputs, on_device, rows)?;
        if rows == 0 {
            return Ok(());
        }

        let ir = graph.graph();
        let mut plan = Plan::new(graph, rows, inputs)?;
        if resident.is_some() {
            // The results stay where they are computed.
            plan.direct_output.fill(None);
        }
        let host_only = |owner: &ValueId| matches!(ir.node(*owner),Node::Input {index} if self.host_inputs.contains(index));
        if budget > 0
            && rows == 1
            && let Some(fusion) = &self.fusion
        {
            plan.fuse(budget, |id| {
                fusion.select(graph, id).filter(|spec| {
                    spec.inputs
                        .iter()
                        .all(|v| v.index() < id.index() && !host_only(v))
                })
            });
        }
        let mut host = State::new(graph, inputs, &[], None, None, rows);
        host.is_on_device = on_device.iter().map(Option::is_some).collect();
        let mut pool = Pool::default();
        let mut placement = Placement::new(ir, &plan, budget);
        let weight_key = |id: ValueId| {
            if cache_keys.is_empty() || ir.cardinality(id) != Cardinality::Shared {
                return None;
            }
            let Node::Input { index } = *ir.node(id) else {
                return None;
            };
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
        for (id, index, key) in weights() {
            if ir.is_required(id)
                && let Some(old) = self.cache.weights.remove(&index)
                && old.key == key
                && old.descriptor == inputs[index].descriptor
            {
                placement.insert(id, old.buffer);
            }
        }
        for (&id, buffer) in ir.inputs().iter().zip(on_device) {
            let Some(buffer) = buffer.as_ref().filter(|_| ir.is_required(id)) else {
                continue;
            };
            if placement.has_room(id) {
                placement.insert(id, buffer.clone());
            } else {
                let bytes = plan.byte_len[id.index()];
                let device = &mut *self.device;
                host.results[id.index()] = Some(Scratch::download(&mut pool, bytes, |data| {
                    device.download(buffer, data)
                })?);
            }
        }
        // Drop stale or unused entries before allocating anything. Cached inputs
        // now participate in exactly the same victim selection as fresh uploads.
        self.cache.weights.clear();
        self.cache.bytes = 0;
        let decisions = self
            .costs
            .as_ref()
            .filter(|_| resident.is_none() && self.host_inputs.is_empty())
            .and_then(|model| {
                model.place(graph, &plan, inputs, self.device, budget, |v| {
                    (host.available(v), placement.get(v).is_some())
                })
            });
        let device = &mut *self.device;
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || plan.skip[id.index()] {
                continue;
            }
            let start = self.profile.is_some().then(Instant::now);
            let (mut uploaded, mut downloaded) = (0, 0);
            let reads = plan.reads(id, node);
            let fused = plan.fused.get(id.index()).and_then(Option::as_ref);
            let selection = match *node {
                Node::MatMul { lhs, rhs } if fused.is_none() => {
                    plan.selection(rhs).map(|(w, i)| [lhs, w, i])
                }
                _ => None,
            };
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
            let operands: Vec<_> = bindings()
                .map(|input| {
                    let owner = plan.storage[input.index()];
                    let is_constant = match *ir.node(owner) {
                        Node::Input { index } => inputs[index].is_constant,
                        _ => ir.cardinality(owner) == Cardinality::Shared,
                    };
                    Operand {
                        descriptor: graph.descriptor(input).expect("resolved operand"),
                        offset: plan.start[input.index()].unwrap_or(0),
                        is_constant,
                    }
                })
                .collect();
            let op = DeviceOp {
                id,
                node: graph.node(id),
                operands: &operands,
                output: graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "has no type"))?,
                rows: if ir.cardinality(id) == Cardinality::Shared {
                    1
                } else {
                    rows
                },
            };
            let victims = if budget == 0
                || decisions.as_ref().is_some_and(|d| !d[id.index()])
                || (!self.host_inputs.is_empty() && reads.iter().any(host_only))
            {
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
                    .victims(&reads, plan.byte_len[id.index()], workspace, |owner| {
                        host.available(owner)
                    })
                    .map(|victims| (victims, workspace))
            });
            let on_device = victims.is_some();
            if let Some((victims, workspace)) = victims {
                for owner in victims {
                    let spill = host.ensure(owner, &plan, &mut pool, device, &placement)?;
                    downloaded += spill;
                    placement.evict(owner, spill);
                }
                for &owner in &reads {
                    if placement.get(owner).is_none() {
                        let data = host.operand(owner, &plan, rows)?.data;
                        uploaded += data.byte_len();
                        placement.insert(owner, Arc::new(device.upload(data)?));
                    }
                }
                let buffers: Vec<_> = bindings()
                    .map(|input| {
                        &**placement
                            .get(plan.storage[input.index()])
                            .expect("resident operand")
                    })
                    .collect();
                let result = if fused.is_some() {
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
                placement.insert(id, Arc::new(result));
                placement.account_workspace(workspace);
            } else {
                for &owner in &reads {
                    downloaded += host.ensure(owner, &plan, &mut pool, device, &placement)?;
                }
                host.compute_host(id, &plan, &mut pool, outputs)?;
            }
            for owner in reads {
                placement.consumed(owner, id);
                if plan.last_use[owner.index()] == id.index() {
                    // A finished weight has no next reader. Placement discards
                    // it first under pressure, before spilling live results.
                    if weight_key(owner).is_some() {
                        continue;
                    }
                    placement.remove(owner);
                    host.release(owner, &mut pool);
                }
            }
            if let (Some(start), Some(profile)) = (start, &mut self.profile) {
                profile.push(OpProfile {
                    id,
                    selected: selection.is_some(),
                    kernel: if on_device && fused.is_none() {
                        device.last_kernel()
                    } else {
                        None
                    },
                    fused: fused.map(|f| f.name),
                    on_device,
                    elapsed: start.elapsed(),
                    uploaded,
                    downloaded,
                });
            }
        }
        if let Some(resident) = resident {
            for &id in ir.outputs() {
                let owner = plan.storage[id.index()];
                let whole = host.descriptor(id)?.byte_size(1)? == plan.byte_len[owner.index()];
                let buffer = match placement.get(owner) {
                    Some(buffer) if whole => buffer.clone(),
                    _ => {
                        host.ensure(owner, &plan, &mut pool, device, &placement)?;
                        Arc::new(device.upload(host.operand(id, &plan, 1)?.data)?)
                    }
                };
                resident.outputs.push(buffer);
            }
        }
        for &id in ir.outputs().iter().take(outputs.len()) {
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
                // A device can leave bytes unwritten, so initialize them.
                device.download(buffer, outputs[position].data.zeroed_bytes()?)?;
            } else {
                host.ensure(owner, &plan, &mut pool, device, &placement)?;
            }
        }
        if !outputs.is_empty() {
            host.finish(&plan, outputs)?;
        }
        for (id, index, key) in weights() {
            if let Some(buffer) = placement.remove(id) {
                self.cache.bytes += plan.byte_len[id.index()];
                self.cache.weights.insert(
                    index,
                    Weight {
                        key,
                        descriptor: inputs[index].descriptor.clone(),
                        buffer,
                    },
                );
            }
        }
        self.resources = placement.stats;
        Ok(())
    }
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
