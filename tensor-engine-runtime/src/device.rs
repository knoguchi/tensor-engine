//! Synchronous execution with a single optional device and CPU fallback.
use super::{
    Plan, Pool, Scratch, State, check_inputs, check_outputs, internal, placement::Placement,
};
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
    /// In the order returned by [Node::operands].
    pub operands: &'a [Operand<'a>],
    pub output: &'a TensorDescriptor,
    /// Number of rows to produce. Shared intermediates produce one row.
    pub rows: usize,
}

/// A synchronous backend for [execute_on]. Buffers own their allocations and
/// must release them on drop, including after failed calls. Complete every
/// operation before returning. Treat inputs as immutable.
pub trait Device {
    type Buffer;

    /// Additional peak workspace in bytes, or None for an unsupported call.
    /// Check the shapes, types, offsets and constant operands here.
    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize>;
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

struct Weight<B> {
    key: [u8; 16],
    descriptor: TensorDescriptor,
    buffer: B,
}

/// Keep immutable shared graph inputs on one device across synchronous calls.
/// The exclusive borrow binds all retained buffers to their original device.
/// Drop the session or call [Self::clear] to release them.
pub struct DeviceSession<'d, D: Device> {
    device: &'d mut D,
    weights: std::collections::BTreeMap<usize, Weight<D::Buffer>>,
    cached_bytes: usize,
}

impl<'d, D: Device> DeviceSession<'d, D> {
    pub fn new(device: &'d mut D) -> Self {
        Self {
            device,
            weights: Default::default(),
            cached_bytes: 0,
        }
    }

    /// Inspect backend statistics without replacing the device.
    pub fn device(&self) -> &D {
        self.device
    }

    /// Logical bytes held between calls.
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    pub fn clear(&mut self) {
        self.weights.clear();
        self.cached_bytes = 0;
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
        if budget == 0 || self.cached_bytes > budget {
            self.clear();
        }
        let result = self.run(graph, inputs, cache_keys, outputs, budget);
        if result.is_err() {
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
        budget: usize,
    ) -> Result<(), TensorError> {
        if budget == 0 {
            return super::execute(graph, inputs, outputs);
        }
        let rows = check_outputs(graph, outputs)?;
        check_inputs(graph, inputs, rows)?;
        if rows == 0 {
            return Ok(());
        }

        let ir = graph.graph();
        let plan = Plan::new(graph, rows, inputs)?;
        let mut host = State::new(graph, inputs, &[], None, rows);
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
                && let Some(old) = self.weights.remove(&index)
                && old.key == key
                && old.descriptor == inputs[index].descriptor
            {
                placement.insert(id, old.buffer);
            }
        }
        // Drop stale or unused entries before allocating anything. Cached inputs
        // now participate in exactly the same victim selection as fresh uploads.
        self.clear();
        let device = &mut *self.device;
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || plan.skip[id.index()] {
                continue;
            }
            let reads = plan.reads(node);

            // The host MatMul can consume an unmaterialized Gather directly.
            // That selection is not a dense operand for a device kernel.
            let selected =
                matches!(*node, Node::MatMul { rhs, .. } if plan.selection(rhs).is_some());
            let operands: Vec<_> = node
                .operands()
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
                node,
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
            let victims = if selected {
                None
            } else {
                device.workspace(&op)
            }
            .and_then(|workspace| {
                placement.victims(&reads, plan.byte_len[id.index()], workspace, |owner| {
                    host.available(owner)
                })
            });
            if let Some(victims) = victims {
                for owner in victims {
                    host.ensure(owner, &plan, &mut pool, device, &placement)?;
                    placement.remove(owner);
                }
                for &owner in &reads {
                    if placement.get(owner).is_none() {
                        let data = host.operand(owner, &plan, rows)?.data;
                        placement.insert(owner, device.upload(data)?);
                    }
                }
                let buffers: Vec<_> = node
                    .operands()
                    .map(|input| {
                        placement
                            .get(plan.storage[input.index()])
                            .expect("resident operand")
                    })
                    .collect();
                let result = device.compute(&op, &buffers)?;
                placement.insert(id, result);
            } else {
                for &owner in &reads {
                    host.ensure(owner, &plan, &mut pool, device, &placement)?;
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
        }
        for &id in ir.outputs() {
            let owner = plan.storage[id.index()];
            if placement.get(owner).is_some() {
                host.ensure(owner, &plan, &mut pool, device, &placement)?;
            }
        }
        host.finish(&plan, outputs)?;
        for (id, index, key) in weights() {
            if let Some(buffer) = placement.remove(id) {
                self.cached_bytes += plan.byte_len[id.index()];
                self.weights.insert(
                    index,
                    Weight {
                        key,
                        descriptor: inputs[index].descriptor.clone(),
                        buffer,
                    },
                );
            }
        }
        Ok(())
    }
}

impl State<'_, '_> {
    fn available(&self, owner: ValueId) -> bool {
        matches!(self.graph.graph().node(owner), Node::Input { .. })
            || self.results[owner.index()].is_some()
    }

    fn ensure<D: Device>(
        &mut self,
        owner: ValueId,
        plan: &Plan<'_>,
        pool: &mut Pool,
        device: &mut D,
        placement: &Placement<'_, D::Buffer>,
    ) -> Result<(), TensorError> {
        if !self.available(owner) {
            let buffer = placement
                .get(owner)
                .ok_or_else(|| internal(owner, "has no storage"))?;
            self.results[owner.index()] = Some(Scratch::download(
                pool,
                plan.byte_len[owner.index()],
                |bytes| device.download(buffer, bytes),
            )?);
        }
        Ok(())
    }
}
