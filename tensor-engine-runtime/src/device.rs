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
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) || plan.skip[id.index()] {
            continue;
        }
        let reads = plan.reads(node);

        // The host MatMul can consume an unmaterialized Gather directly.
        // That selection is not a dense operand for a device kernel.
        let selected = matches!(*node, Node::MatMul { rhs, .. } if plan.selection(rhs).is_some());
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
    host.finish(&plan, outputs)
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
