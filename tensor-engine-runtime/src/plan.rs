use super::internal;
use tensor_engine_core::{DType, TensorBatch, TensorDescriptor, TensorError};
use tensor_engine_ir::{Cardinality, Extent, Node, ResolvedGraph, ValueId};

/// Logical storage for a backend that records the original graph in order.
/// Reshapes alias their source. Slices and gathers are materialized, with
/// no runtime-specific operand offsets, selected products or fusion.
/// Physical allocation and stream ordering remain the backend's responsibility.
pub struct StoragePlan {
    storage: Vec<ValueId>,
    byte_len: Vec<usize>,
    last_use: Vec<usize>,
}

impl StoragePlan {
    /// Plan from declared input cardinalities without allocating input data.
    pub fn new(graph: &ResolvedGraph<'_>, rows: usize) -> Result<Self, TensorError> {
        let plan = Plan::build(graph, rows, Execution::Recorded)?;
        Ok(Self {
            storage: plan.storage,
            byte_len: plan.byte_len,
            last_use: plan.last_use,
        })
    }

    /// Storage owner before assigning any physical buffer slots.
    pub fn owner(&self, id: ValueId) -> ValueId {
        self.storage[id.index()]
    }

    /// Size in bytes of this value at the planned row count.
    pub fn byte_len(&self, id: ValueId) -> usize {
        self.byte_len[id.index()]
    }

    /// Last reader of the owner, including all aliases. Zero means no
    /// readers and usize::MAX keeps the value alive through output export.
    pub fn last_use(&self, id: ValueId) -> usize {
        self.last_use[self.owner(id).index()]
    }
}

enum Execution<'a> {
    /// With the inputs, and whether products can convert `Int8` matrices.
    Runtime(&'a [TensorBatch<'a>], bool),
    Recorded,
}

/// How the operators of a graph map to calls of the backend.
pub(super) type Plan<'g> = PlanWith<&'g ResolvedGraph<'g>>;
pub(super) struct PlanWith<G> {
    pub(super) joint: Option<(Vec<bool>, crate::JointStats)>,
    pub(super) graph: G,
    /// Projection root, secondary state output and [T,B,R,C].
    pub(super) scans: Vec<(ValueId, ValueId, [usize; 4])>,
    pub(super) fused: Vec<Option<super::Replacement>>,
    /// Inclusive budget interval that leaves every fusion decision unchanged.
    pub(super) fusion_budget: std::ops::RangeInclusive<usize>,
    /// The value that holds the elements. A reshaped value and a slice that
    /// is contiguous in its operand have none themselves.
    pub(super) storage: Vec<ValueId>,
    /// Checked size of a materialized value. Shared intermediates use one row.
    pub(super) byte_len: Vec<usize>,
    /// Where a value starts in its storage, in bytes, if it is a part of it.
    pub(super) start: Vec<Option<usize>>,
    /// Values that are never computed on their own.
    pub(super) skip: Vec<bool>,
    /// Results of `dequantize` that only products read, see `converted`.
    converts: Vec<bool>,
    /// For a converted matrix whose elements are those of a `gather`, see `selection`.
    chosen: Vec<Option<Chosen>>,
    /// The output that a value is computed into, if nothing else reads it.
    pub(super) direct_output: Vec<Option<usize>>,
    /// Position of the last operator that reads a stored value.
    pub(super) last_use: Vec<usize>,
}

/// The indices of a `gather`, with the leading dimensions of the right operand.
struct Chosen {
    gather: ValueId,
    indices: TensorDescriptor,
}

/// The matrices of a right operand that is used in place.
#[derive(Clone, Copy)]
pub(super) struct Selection<'a> {
    pub matrices: ValueId,
    pub indices: ValueId,
    /// If the product converts the `Int8` matrices. A `reshape` can give the
    /// indices other dimensions, but not another order.
    pub converted: Option<&'a TensorDescriptor>,
}

impl<'g> Plan<'g> {
    pub(super) fn new(
        graph: &'g ResolvedGraph<'g>,
        rows: usize,
        inputs: &[TensorBatch<'_>],
        converts: bool,
    ) -> Result<Self, TensorError> {
        Self::build(graph, rows, Execution::Runtime(inputs, converts))
    }

    fn build(
        graph: &'g ResolvedGraph<'g>,
        rows: usize,
        execution: Execution<'_>,
    ) -> Result<Self, TensorError> {
        let ir = graph.graph();
        let mut plan = Plan {
            graph,
            fused: Vec::new(),
            fusion_budget: 0..=usize::MAX,
            scans: Vec::new(),
            joint: None,
            storage: Vec::new(),
            byte_len: Vec::with_capacity(ir.nodes().count()),
            start: Vec::new(),
            skip: Vec::new(),
            converts: Vec::new(),
            chosen: Vec::new(),
            direct_output: Vec::new(),
            last_use: Vec::new(),
        };
        for (id, node) in ir.nodes() {
            let one_row = rows == 1 || ir.cardinality(id) == Cardinality::Shared;
            // Check before planning dependent slice offsets or writing any output.
            // Reducing an empty axis can give a nonempty, oversized result.
            let bytes = if let (Execution::Runtime(inputs, _), Node::Input { index }) =
                (&execution, node)
            {
                let input = &inputs[*index];
                input
                    .descriptor
                    .byte_size(if input.is_constant { 1 } else { rows })?
            } else if ir.is_required(id) || matches!(node, Node::Input { .. }) {
                graph
                    .descriptor(id)
                    .ok_or_else(|| internal(id, "has no type"))?
                    .byte_size(if one_row { 1 } else { rows })?
            } else {
                0
            };
            plan.byte_len.push(bytes);
            let part = match *graph.node(id) {
                Node::Reshape { input, .. } => Some((input, plan.start[input.index()])),
                Node::Slice {
                    input,
                    axis,
                    start: Extent::Fixed(start),
                    ..
                } if one_row && matches!(execution, Execution::Runtime(..)) => plan
                    .start_of_slice(input, axis, start)
                    .map(|start| (input, Some(start))),
                _ => None,
            };
            plan.skip
                .push(part.is_some() || matches!(node, Node::Input { .. }));
            let (storage, start) = match part {
                Some((input, start)) => (plan.storage[input.index()], start),
                None => (id, None),
            };
            plan.storage.push(storage);
            plan.start.push(start);
        }

        if let Execution::Runtime(inputs, converts) = execution {
            plan.select_products();
            if converts {
                plan.convert_products();
                plan.select_converted_products(inputs);
            }
        }

        plan.last_use = vec![0; plan.skip.len()];
        for (id, node) in ir.nodes() {
            if ir.is_required(id) && !plan.skip[id.index()] {
                for operand in plan.reads(id, node) {
                    plan.last_use[operand.index()] = id.index();
                }
            }
        }
        plan.direct_output = vec![None; plan.skip.len()];
        for (position, &output) in ir.outputs().iter().enumerate() {
            let storage = plan.storage[output.index()].index();
            let is_free = storage == output.index() && plan.last_use[storage] == 0;
            let is_only = ir
                .outputs()
                .iter()
                .filter(|other| plan.storage[other.index()].index() == storage)
                .count()
                == 1;
            if is_free && is_only {
                plan.direct_output[storage] = Some(position);
            }
            // Never reached, so the value is kept until the end.
            plan.last_use[storage] = usize::MAX;
        }
        Ok(plan)
    }

    fn select_products(&mut self) {
        let ir = self.graph.graph();
        // `matmul` can use selected matrices in place. Do that if it makes
        // the copy that `gather` would produce unnecessary.
        let mut selects = vec![false; self.skip.len()];
        for (id, node) in ir.nodes() {
            if let Node::Gather { input, axis: 0, .. } = *node {
                selects[id.index()] = self.rank(input) == 3;
            }
        }
        for (id, node) in ir.nodes().filter(|&(id, _)| ir.is_required(id)) {
            let selected = match *node {
                Node::MatMul { lhs, rhs }
                    if lhs != rhs
                        && self.rank(lhs) >= 2
                        && !self
                            .graph
                            .descriptor(lhs)
                            .is_some_and(|d| d.encoding.is_half()) =>
                {
                    Some(rhs)
                }
                _ => None,
            };
            for operand in node.operands().filter(|&operand| Some(operand) != selected) {
                selects[operand.index()] = false;
            }
            if ir.outputs().contains(&id) {
                selects[id.index()] = false;
            }
        }
        for (skip, selects) in self.skip.iter_mut().zip(selects) {
            *skip |= selects;
        }
    }

    /// `matmul` can convert the elements of an `Int8` matrix one by one. Do that
    /// if nothing else needs the `Float32` matrix, which is four times as large.
    fn convert_products(&mut self) {
        let ir = self.graph.graph();
        let is_int8 = |id: ValueId| {
            let ty = self.graph.descriptor(id);
            ty.is_some_and(|ty| ty.dtype == DType::Int8 && ty.rank() >= 2)
        };
        let mut converts: Vec<bool> = ir
            .nodes()
            .map(|(_, node)| matches!(*node, Node::Dequantize { input } if is_int8(input)))
            .collect();
        for (id, node) in ir.nodes().filter(|&(id, _)| ir.is_required(id)) {
            let matrix = match *node {
                Node::MatMul { lhs, rhs }
                    if lhs != rhs
                        && !self
                            .graph
                            .descriptor(lhs)
                            .is_some_and(|d| d.encoding.is_half()) =>
                {
                    Some(rhs)
                }
                _ => None,
            };
            for operand in node.operands().filter(|&operand| Some(operand) != matrix) {
                converts[operand.index()] = false;
            }
            if ir.outputs().contains(&id) {
                converts[id.index()] = false;
            }
        }
        for (id, _) in ir.nodes() {
            // A reshaped matrix has other readers than the matrix itself.
            let owner = self.storage[id.index()];
            if owner != id {
                converts[owner.index()] = false;
            }
        }
        for (skip, &converts) in self.skip.iter_mut().zip(&converts) {
            *skip |= converts;
        }
        self.converts = converts;
    }

    /// The matrices that `convert_products` found can also be selected in place.
    /// Do that for a `gather` that nothing else reads.
    fn select_converted_products(&mut self, inputs: &[TensorBatch<'_>]) {
        let ir = self.graph.graph();
        let is_constant = |id: ValueId| match *ir.node(self.storage[id.index()]) {
            Node::Input { index } => inputs[index].is_constant,
            _ => ir.cardinality(id) == Cardinality::Shared,
        };
        let shape = |id: ValueId| self.graph.descriptor(id).map(|ty| &ty.shape[..]);
        // The `gather` with the same matrices in the same order.
        let mut source: Vec<Option<ValueId>> = vec![None; self.skip.len()];
        for (id, node) in ir.nodes() {
            source[id.index()] = match *node {
                Node::Gather { input, axis: 0, .. }
                    if self.rank(input) == 3 && is_constant(input) =>
                {
                    Some(id)
                }
                Node::Reshape { input, .. } => source[input.index()].filter(|_| {
                    let sizes = shape(id).zip(shape(input));
                    sizes.is_some_and(|(to, from)| {
                        to.len() >= 2 && to[to.len() - 2..] == from[from.len() - 2..]
                    })
                }),
                Node::Dequantize { input } if self.converts[id.index()] => source[input.index()],
                _ => None,
            };
        }
        let mut selects = vec![true; self.skip.len()];
        for (id, node) in ir.nodes().filter(|&(id, _)| ir.is_required(id)) {
            for operand in node.operands() {
                let Some(gather) = source[operand.index()] else {
                    continue;
                };
                // Products are the only readers of a converted matrix.
                if !self.converts[operand.index()] && source[id.index()] != Some(gather) {
                    selects[gather.index()] = false;
                }
            }
            if let Some(gather) = source[id.index()]
                && ir.outputs().contains(&id)
            {
                selects[gather.index()] = false;
            }
        }
        self.chosen.resize_with(self.skip.len(), || None);
        for (id, _) in ir.nodes().filter(|&(id, _)| self.converts[id.index()]) {
            if let Some(gather) = source[id.index()].filter(|gather| selects[gather.index()])
                && let Some(shape) = shape(id)
            {
                self.skip[gather.index()] = true;
                self.chosen[id.index()] = Some(Chosen {
                    gather,
                    indices: TensorDescriptor::new(DType::UInt32, &shape[..shape.len() - 2]),
                });
            }
        }
    }

    /// The `Int8` matrix of a right operand that the product converts.
    pub(super) fn converted(&self, rhs: ValueId) -> Option<ValueId> {
        match *self.graph.graph().node(rhs) {
            Node::Dequantize { input } if self.converts.get(rhs.index()) == Some(&true) => {
                Some(input)
            }
            _ => None,
        }
    }

    /// Where a slice of `input` starts in the storage of `input`, in bytes, if
    /// it is contiguous.
    fn start_of_slice(&self, input: ValueId, axis: usize, start: usize) -> Option<usize> {
        let ty = self.graph.descriptor(input)?;
        // An empty tensor can have dimensions whose product overflows.
        if ty.shape.contains(&0) || ty.shape[..axis].iter().any(|&dim| dim != 1) {
            return None;
        }
        let (elements, bytes) = ty.block();
        let offset = start * ty.shape[axis + 1..].iter().product::<usize>() / elements * bytes;
        Some(self.start[input.index()].unwrap_or(0) + offset)
    }

    fn rank(&self, id: ValueId) -> usize {
        self.graph.descriptor(id).map_or(0, |ty| ty.rank())
    }

    /// The matrices and indices of a right operand that is used in place.
    pub(super) fn selection(&self, rhs: ValueId) -> Option<Selection<'_>> {
        let chosen = self.chosen.get(rhs.index()).and_then(Option::as_ref);
        let gather = chosen.map_or(rhs, |chosen| chosen.gather);
        match *self.graph.graph().node(gather) {
            Node::Gather { input, indices, .. } if self.skip[gather.index()] => Some(Selection {
                matrices: input,
                indices,
                converted: chosen.map(|chosen| &chosen.indices),
            }),
            _ => None,
        }
    }

    /// Whether the readers of a value compute it, so that it has no storage.
    pub(super) fn is_in_place(&self, id: ValueId) -> bool {
        self.selection(id).is_some()
            || self.converted(id).is_some()
            || self
                .chosen
                .iter()
                .flatten()
                .any(|chosen| chosen.gather == self.storage[id.index()])
    }

    // Recompute liveness backwards from all exported storage owners.
    // Shared intermediates required outside a replacement stay live.
    pub(super) fn fuse(
        &mut self,
        budget: usize,
        select: impl Fn(ValueId) -> Option<super::Replacement>,
    ) {
        let ir = self.graph.graph();
        let mut live = vec![false; self.storage.len()];
        self.fused.resize(live.len(), None);
        self.last_use.fill(0);
        for output in ir.outputs() {
            let owner = self.storage[output.index()].index();
            live[owner] = true;
            self.last_use[owner] = usize::MAX;
        }
        for (id, node) in ir.nodes().collect::<Vec<_>>().into_iter().rev() {
            let i = id.index();
            if self.skip[i] {
                continue;
            }
            if !live[i] {
                self.skip[i] = true;
                continue;
            }
            // Preserve mandatory multi-output replacements installed by scan lowering.
            if self.fused[i].is_none()
                && let Some(spec) = select(id)
                && spec.inputs.iter().all(|v| {
                    v.index() < i
                        && ir.is_required(*v)
                        && (!self.skip[v.index()] || matches!(ir.node(*v), Node::Input { .. }))
                        && self.storage[v.index()] == *v
                })
            {
                let bytes = spec.inputs.iter().try_fold(self.byte_len[i], |n, v| {
                    n.checked_add(self.byte_len[v.index()])
                });
                // The same decisions produce the same live set at each
                // earlier node. Include declined candidates so a larger
                // budget can unlock replacements on the next submission.
                if let Some(required) = bytes {
                    let (lo, hi) = (*self.fusion_budget.start(), *self.fusion_budget.end());
                    if required <= budget {
                        self.fusion_budget = lo.max(required)..=hi;
                        self.fused[i] = Some(spec);
                    } else {
                        self.fusion_budget = lo..=hi.min(required - 1);
                    }
                }
            }
            for owner in self.reads(id, node) {
                live[owner.index()] = true;
                self.last_use[owner.index()] = self.last_use[owner.index()].max(i);
                self.direct_output[owner.index()] = None;
            }
        }
    }

    /// Unique storage owners read by the call, in first operand order.
    pub(super) fn reads(&self, id: ValueId, node: &Node) -> Vec<ValueId> {
        let mut reads = Vec::with_capacity(3);
        let mut add = |value: ValueId| {
            let owner = self.storage[value.index()];
            if !reads.contains(&owner) {
                reads.push(owner);
            }
        };
        if let Some(Some(spec)) = self.fused.get(id.index()) {
            for &input in &spec.inputs {
                add(input);
            }
            return reads;
        }
        for operand in node.operands() {
            match self.selection(operand) {
                Some(selection) => {
                    add(selection.matrices);
                    add(selection.indices);
                }
                None => add(self.converted(operand).unwrap_or(operand)),
            }
        }
        reads
    }
}

// Move the owned tables between calls without keeping a reference to the
// previous resolution, its input buffers or its output destinations.
impl<G> PlanWith<G> {
    pub(super) fn bind<T>(self, graph: T) -> PlanWith<T> {
        PlanWith {
            graph,
            joint: self.joint,
            fused: self.fused,
            fusion_budget: self.fusion_budget,
            scans: self.scans,
            storage: self.storage,
            byte_len: self.byte_len,
            start: self.start,
            skip: self.skip,
            converts: self.converts,
            chosen: self.chosen,
            direct_output: self.direct_output,
            last_use: self.last_use,
        }
    }
}
