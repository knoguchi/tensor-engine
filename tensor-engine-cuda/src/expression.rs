//! Fusion of elementwise operations.
//!
//! A chain of `add`, `mul`, `exp` and the like needs one kernel launch for
//! each operation, which takes longer than the work itself when the tensors
//! are small. [Expressions] evaluates the whole chain for each output element
//! in one launch instead. It looks through `reshape`, `slice` and `transpose`,
//! which only change where an element is, and computes the parts of nested
//! `concat` directly into the result. It works on any graph.
mod epilogue;
mod u8_product;
use super::graph::GraphBuffer;
use super::strided::{Adders, blocks};
use super::{Device, driver_error, error};
use cudarc::driver::{
    CudaFunction, CudaModule, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg,
};
pub use epilogue::EpilogueMode;
use epilogue::Projection;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use tensor_engine_core::{DType, ErrorCode, TensorError};
use tensor_engine_ir::{BinaryOp, Extent, Graph, MAX_RANK, Node, ResolvedGraph, UnaryOp, ValueId};
use tensor_engine_runtime::strided::{binary_code, unary_code};
use tensor_engine_runtime::{DeviceOp, Fusion, Replacement};

const LEAVES: usize = 8;
const STEPS: usize = 32;
/// The axes of the output, and the one that `reduce_sum` adds up.
const AXES: usize = MAX_RANK + 1;
const SUM_AXIS: usize = MAX_RANK;

const LOAD: u8 = 5;
const CONSTANT: u8 = 6;
/// Converts the bits of a `UInt32`.
const FROM_UINT32: u8 = 14;

pub(super) struct Functions {
    gemv_u8: CudaFunction,
    gemm_u8: CudaFunction,
    gemv_bias: CudaFunction,
    gemm_bias: CudaFunction,
    map: CudaFunction,
    chain: CudaFunction,
    warp_sum: CudaFunction,
    sum: CudaFunction,
    long_sum: CudaFunction,
    join_sums: CudaFunction,
}

impl Functions {
    pub fn load(module: &Arc<CudaModule>) -> Result<Self, TensorError> {
        let function = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| driver_error("find a kernel", &e))
        };
        Ok(Self {
            gemv_u8: function("gemv_u8_f32")?,
            gemm_u8: function("gemm_u8_f32")?,
            gemv_bias: function("gemv_bias")?,
            gemm_bias: function("gemm_bias")?,
            map: function("expression_map")?,
            chain: function("expression_chain")?,
            warp_sum: function("expression_warp_sum")?,
            sum: function("expression_sum")?,
            long_sum: function("expression_long_sum")?,
            join_sums: function("expression_join_sums")?,
        })
    }
}

/// `Leaf` of the kernels. `data` is filled in at launch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Leaf {
    data: u64,
    start: i64,
    steps: [u32; MAX_RANK],
    reduce_step: u32,
    /// 0 for elements of 32 bits, 1 for `Int8`, and 2 for `UInt8`.
    kind: u32,
    row_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Step {
    op: u8,
    a: u8,
    b: u8,
    unused: u8,
    constant: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Expression {
    out: u64,
    out_start: i64,
    count: u32,
    axes: u32,
    leaves: u32,
    steps: u32,
    reduce_len: u32,
    row_step: u32,
    dims: [u32; MAX_RANK],
    out_steps: [u32; MAX_RANK],
    leaf: [Leaf; LEAVES],
    step: [Step; STEPS],
}

// SAFETY: plain numbers, with the layout of the C struct.
unsafe impl DeviceRepr for Expression {}

/// The position along one axis of a value, as a linear function of the
/// position in the result.
#[derive(Clone, Copy, Default, PartialEq)]
struct Position {
    start: i64,
    steps: [u32; AXES],
}

type Access = [Position; MAX_RANK];

/// A part of the result, `from..to` along each axis.
#[derive(Clone, Copy)]
struct Region {
    from: [i64; AXES],
    to: [i64; AXES],
}

/// Which operations of a graph can be computed together. Does not depend on
/// the shapes, so it can be kept with the graph.
pub struct Cones {
    byte_products: HashMap<ValueId, [ValueId; 2]>,
    projections: HashMap<ValueId, Projection>,
    /// For the last operation of each cone, the others, in order of position.
    absorbed: Vec<Option<Vec<ValueId>>>,
}

fn is_view(node: &Node) -> bool {
    matches!(
        node,
        Node::Reshape { .. } | Node::Slice { .. } | Node::Transpose { .. }
    )
}

fn is_elementwise(node: &Node) -> bool {
    matches!(
        node,
        Node::Scalar { .. }
            | Node::Unary { .. }
            | Node::Binary { .. }
            | Node::Dequantize { .. }
            | Node::Convert {
                dtype: DType::Float32,
                ..
            }
    )
}

/// The value that a view shows, through any number of views.
fn behind_views(graph: &Graph, mut id: ValueId) -> ValueId {
    while let node = graph.node(id)
        && is_view(node)
        && let Some(input) = node.operands().next()
    {
        id = input;
    }
    id
}

impl Cones {
    pub fn new(graph: &Graph) -> Self {
        let mut readers = vec![Vec::new(); graph.nodes().count()];
        for (id, node) in graph.nodes().filter(|&(id, _)| graph.is_required(id)) {
            for operand in node.operands() {
                readers[operand.index()].push(id);
            }
        }
        let absorbed: Vec<_> = graph
            .nodes()
            .map(|(id, node)| {
                let is_root = is_elementwise(node) && !matches!(node, Node::Scalar { .. })
                    || matches!(
                        node,
                        Node::Slice { .. }
                            | Node::Transpose { .. }
                            | Node::Concat { .. }
                            | Node::ReduceSum { .. }
                    );
                (is_root && graph.is_required(id)).then(|| Self::absorb(graph, &readers, id))
            })
            .collect();
        let projections = graph
            .nodes()
            .filter_map(|(id, _)| {
                Some((
                    id,
                    Projection::detect(graph, id, absorbed[id.index()].as_deref()?, &readers)?,
                ))
            })
            .collect();
        Self {
            byte_products: graph
                .nodes()
                .filter_map(|(id, node)| {
                    let Node::MatMul { lhs, rhs } = *node else {
                        return None;
                    };
                    let Node::Convert {
                        input,
                        dtype: DType::Float32,
                    } = *graph.node(lhs)
                    else {
                        return None;
                    };
                    (readers[lhs.index()] == [id] && !graph.outputs().contains(&lhs))
                        .then_some((id, [input, rhs]))
                })
                .collect(),
            absorbed,
            projections,
        }
    }

    /// Whether every use of `id` is in the cone, directly or through views.
    fn is_read_only_in(
        cone: &[ValueId],
        graph: &Graph,
        readers: &[Vec<ValueId>],
        id: ValueId,
    ) -> bool {
        !graph.outputs().contains(&id)
            && readers[id.index()].iter().all(|&reader| {
                cone.contains(&reader)
                    || is_view(graph.node(reader))
                        && Self::is_read_only_in(cone, graph, readers, reader)
            })
    }

    fn absorb(graph: &Graph, readers: &[Vec<ValueId>], root: ValueId) -> Vec<ValueId> {
        // `concat` can be split only while nothing was computed from it.
        let copies = |id: &ValueId| {
            let node = graph.node(*id);
            is_view(node) || matches!(node, Node::Concat { .. })
        };
        let mut cone = vec![root];
        let operands = |id: ValueId| {
            graph
                .node(id)
                .operands()
                .map(|operand| behind_views(graph, operand))
        };
        let mut candidates: Vec<_> = operands(root).collect();
        // From the last on, so that all readers of a value are decided.
        while let Some(id) = candidates.iter().copied().max_by_key(|id| id.index()) {
            candidates.retain(|&other| other != id);
            let node = graph.node(id);
            let is_read_only_here = || Self::is_read_only_in(&cone, graph, readers, id);
            let fits = match node {
                Node::Scalar { .. } => true,
                Node::Concat { .. } => {
                    let copying: Vec<_> = cone.iter().copied().filter(copies).collect();
                    Self::is_read_only_in(&copying, graph, readers, id)
                }
                _ => is_elementwise(node) && is_read_only_here(),
            };
            if fits {
                cone.push(id);
                candidates.extend(operands(id));
            }
        }
        cone.remove(0);
        cone.reverse();
        cone
    }
}

/// Launches that compute one value.
struct Program {
    parts: Vec<Part>,
    sums: bool,
}

struct Part {
    expression: Expression,
    /// The input of the replacement that each leaf reads.
    inputs: [usize; LEAVES],
}

struct Builder<'a> {
    graph: &'a ResolvedGraph<'a>,
    root: ValueId,
    absorbed: &'a [ValueId],
    /// Owners of the storage that the program reads.
    inputs: Vec<ValueId>,
    parts: Vec<Part>,
}

/// A program is too large, or a type is not supported.
struct Unsupported;

struct Steps {
    leaves: Vec<(ValueId, Position, u32)>,
    steps: Vec<Step>,
}

impl<'a> Builder<'a> {
    fn shape(&self, id: ValueId) -> &'a [usize] {
        self.graph.descriptor(id).map_or(&[], |ty| &ty.shape)
    }

    /// `None` also for encoded elements, which the kernels do not read.
    fn dtype(&self, id: ValueId) -> Option<DType> {
        self.graph.descriptor(id).and_then(|ty| ty.plain())
    }

    fn is_absorbed(&self, id: ValueId) -> bool {
        id == self.root
            || (self
                .absorbed
                .binary_search_by_key(&id.index(), |other| other.index()))
            .is_ok()
    }

    /// Follows views while the position stays linear.
    fn look_through(&self, mut id: ValueId, access: &mut Access) -> ValueId {
        loop {
            match *self.graph.node(id) {
                Node::Slice {
                    input,
                    axis,
                    start: Extent::Fixed(start),
                    ..
                } => {
                    access[axis].start += start as i64;
                    id = input;
                }
                Node::Transpose {
                    input,
                    ref permutation,
                } => {
                    let old = *access;
                    for (position, &axis) in old.iter().zip(permutation) {
                        access[axis] = *position;
                    }
                    id = input;
                }
                Node::Reshape { input, .. } => {
                    let Some(before) = reshape(self.shape(id), self.shape(input), access) else {
                        return id;
                    };
                    *access = before;
                    id = input;
                }
                _ => return id,
            }
        }
    }

    /// The storage of a value, like in the plan of the runtime for one row,
    /// and where it starts, in elements.
    fn storage(&self, mut id: ValueId) -> (ValueId, i64) {
        let mut first = 0;
        loop {
            match *self.graph.node(id) {
                Node::Reshape { input, .. } => id = input,
                Node::Slice {
                    input,
                    axis,
                    start: Extent::Fixed(start),
                    ..
                } if self.shape(input)[..axis].iter().all(|&dim| dim == 1) => {
                    let inner: usize = self.shape(input)[axis + 1..].iter().product();
                    first += (start * inner) as i64;
                    id = input;
                }
                _ => return (id, first),
            }
        }
    }

    /// Adds the parts of `id` that are in `region` of the result.
    fn copy(&mut self, id: ValueId, mut access: Access, region: Region) -> Result<(), Unsupported> {
        let id = self.look_through(id, &mut access);
        if let Node::Concat { lhs, rhs, axis } = *self.graph.graph().node(id)
            && self.is_absorbed(id)
        {
            let position = access[axis];
            let mut moving = (0..AXES).filter(|&axis| position.steps[axis] != 0);
            let split = self.shape(lhs)[axis] as i64;
            let along = match (moving.next(), moving.next()) {
                (Some(along), None) if position.steps[along] == 1 => Some(along),
                // The result has one position on this axis.
                (None, _) if position.start < split => return self.copy(lhs, access, region),
                (None, _) => {
                    access[axis].start -= split;
                    return self.copy(rhs, access, region);
                }
                _ => None,
            };
            if let Some(along) = along {
                let limit = (split - position.start).clamp(region.from[along], region.to[along]);
                let (mut left, mut right) = (region, region);
                left.to[along] = limit;
                right.from[along] = limit;
                if left.from[along] < limit {
                    self.copy(lhs, access, left)?;
                }
                if limit < right.to[along] {
                    access[axis].start -= split;
                    self.copy(rhs, access, right)?;
                }
                return Ok(());
            }
            if id == self.root {
                return Err(Unsupported);
            }
        }
        let mut steps = Steps {
            leaves: Vec::with_capacity(LEAVES),
            steps: Vec::with_capacity(STEPS),
        };
        self.evaluate(id, &access, &mut steps)?;
        self.finish(steps, region)
    }

    /// Returns the register of the value.
    fn evaluate(&self, id: ValueId, access: &Access, to: &mut Steps) -> Result<u8, Unsupported> {
        let mut access = *access;
        let id = self.look_through(id, &mut access);
        let node = self.graph.graph().node(id);
        let step = if is_elementwise(node) && self.is_absorbed(id) {
            let shape = self.shape(id);
            if self.dtype(id) != Some(DType::Float32) {
                return Err(Unsupported);
            }
            let operand = |operand: ValueId, to: &mut Steps| {
                let from = self.shape(operand);
                let mut broadcast = Access::default();
                for (axis, &dim) in from.iter().enumerate() {
                    if dim != 1 {
                        broadcast[axis] = access[axis + shape.len() - from.len()];
                    }
                }
                self.evaluate(operand, &broadcast, to)
            };
            match *node {
                Node::Scalar { value, .. } => Step {
                    op: CONSTANT,
                    constant: value as f32,
                    ..Default::default()
                },
                // Loading converts the elements.
                Node::Dequantize { input } | Node::Convert { input, .. }
                    if matches!(
                        self.dtype(input),
                        Some(DType::Float32 | DType::Int8 | DType::UInt8)
                    ) =>
                {
                    return operand(input, to);
                }
                Node::Convert { input, .. } if self.dtype(input) == Some(DType::UInt32) => Step {
                    op: FROM_UINT32,
                    a: operand(input, to)?,
                    ..Default::default()
                },
                Node::Unary { op, input } => Step {
                    op: unary_code(op).ok_or(Unsupported)?,
                    a: operand(input, to)?,
                    ..Default::default()
                },
                Node::Binary { op, lhs, rhs } => Step {
                    op: binary_code(op).ok_or(Unsupported)?,
                    a: operand(lhs, to)?,
                    b: operand(rhs, to)?,
                    ..Default::default()
                },
                _ => return Err(Unsupported),
            }
        } else {
            let kind = match self.dtype(id) {
                Some(DType::Float32 | DType::UInt32) => 0,
                Some(DType::Int8) => 1,
                Some(DType::UInt8) => 2,
                _ => return Err(Unsupported),
            };
            let (owner, first) = self.storage(id);
            let mut place = Position {
                start: first,
                ..Default::default()
            };
            let mut size = 1;
            for (axis, &dim) in self.shape(id).iter().enumerate().rev() {
                place.start += access[axis].start * size as i64;
                for (to, &step) in place.steps.iter_mut().zip(&access[axis].steps) {
                    *to += step * size;
                }
                size *= dim as u32;
            }
            let leaf = (owner, place, kind);
            let index = to.leaves.iter().position(|other| *other == leaf);
            let index = index.unwrap_or(to.leaves.len());
            if index == LEAVES {
                return Err(Unsupported);
            }
            if index == to.leaves.len() {
                to.leaves.push(leaf);
            }
            Step {
                op: LOAD,
                a: index as u8,
                ..Default::default()
            }
        };
        // The same operation with the same operands gives the same value.
        let same = |other: &Step| {
            (other.op, other.a, other.b, other.constant.to_bits())
                == (step.op, step.a, step.b, step.constant.to_bits())
        };
        if let Some(register) = to.steps.iter().position(same) {
            return Ok(register as u8);
        }
        if to.steps.len() == STEPS {
            return Err(Unsupported);
        }
        to.steps.push(step);
        Ok(to.steps.len() as u8 - 1)
    }

    fn finish(&mut self, steps: Steps, region: Region) -> Result<(), Unsupported> {
        let shape = self.shape(self.root);
        let mut expression = Expression {
            leaves: steps.leaves.len() as u32,
            steps: steps.steps.len() as u32,
            reduce_len: (region.to[SUM_AXIS] - region.from[SUM_AXIS]) as u32,
            ..Default::default()
        };
        expression.step[..steps.steps.len()].copy_from_slice(&steps.steps);
        let mut inputs = [0; LEAVES];
        for (index, (owner, place, kind)) in steps.leaves.iter().enumerate() {
            let known = self.inputs.iter().position(|input| input == owner);
            inputs[index] = known.unwrap_or_else(|| {
                self.inputs.push(*owner);
                self.inputs.len() - 1
            });
            let leaf = &mut expression.leaf[index];
            leaf.start = place.start;
            for axis in 0..shape.len() {
                leaf.start += region.from[axis] * i64::from(place.steps[axis]);
            }
            leaf.reduce_step = place.steps[SUM_AXIS];
            leaf.kind = *kind;
        }

        // From the last axis on. An axis that continues the one before it in
        // every tensor is merged with it.
        let mut axes = 0;
        let mut dims = [0u32; MAX_RANK];
        let mut out_steps = [0u32; MAX_RANK];
        let mut leaf_steps = [[0u32; MAX_RANK]; LEAVES];
        let (mut size, mut count) = (1usize, 1usize);
        for (axis, &dim) in shape.iter().enumerate().rev() {
            let len = (region.to[axis] - region.from[axis]) as usize;
            let out_step = size as u32;
            expression.out_start += region.from[axis] * size as i64;
            size *= dim;
            count *= len;
            if len == 1 {
                continue;
            }
            let step = |leaf: usize| steps.leaves[leaf].1.steps[axis];
            let merges = axes > 0
                && out_step == out_steps[axes - 1] * dims[axes - 1]
                && (0..steps.leaves.len())
                    .all(|leaf| step(leaf) == leaf_steps[leaf][axes - 1] * dims[axes - 1]);
            if merges {
                dims[axes - 1] *= len as u32;
                continue;
            }
            dims[axes] = len as u32;
            out_steps[axes] = out_step;
            for (leaf, steps) in leaf_steps.iter_mut().enumerate().take(steps.leaves.len()) {
                steps[axes] = step(leaf);
            }
            axes += 1;
        }
        expression.axes = axes as u32;
        expression.count = count.try_into().map_err(|_| Unsupported)?;
        // The kernel has the outermost axis first.
        for axis in 0..axes {
            let from = axes - 1 - axis;
            expression.dims[axis] = dims[from];
            expression.out_steps[axis] = out_steps[from];
            for (leaf, steps) in expression.leaf.iter_mut().zip(&leaf_steps) {
                leaf.steps[axis] = steps[from];
            }
        }
        self.parts.push(Part { expression, inputs });
        Ok(())
    }

    fn build(mut self) -> Result<(Vec<ValueId>, Program), Unsupported> {
        let root = self.root;
        let shape = self.shape(root);
        let mut access = Access::default();
        let mut region = Region {
            from: [0; AXES],
            to: [1; AXES],
        };
        for (axis, &dim) in shape.iter().enumerate() {
            if dim != 1 {
                access[axis].steps[axis] = 1;
            }
            region.to[axis] = dim as i64;
        }
        let sums = if let Node::ReduceSum { input, axis } = *self.graph.graph().node(root) {
            access[axis] = Position::default();
            access[axis].steps[SUM_AXIS] = 1;
            region.to[SUM_AXIS] = self.shape(input)[axis] as i64;
            let mut steps = Steps {
                leaves: Vec::with_capacity(LEAVES),
                steps: Vec::with_capacity(STEPS),
            };
            self.evaluate(input, &access, &mut steps)?;
            self.finish(steps, region)?;
            true
        } else {
            self.copy(root, access, region)?;
            false
        };
        Ok((
            self.inputs,
            Program {
                parts: self.parts,
                sums,
            },
        ))
    }
}

/// Positions in a tensor of shape `before` from those in the same elements of
/// shape `after`. None if they are not linear, which is when an axis is split.
fn reshape(after: &[usize], before: &[usize], access: &Access) -> Option<Access> {
    let mut result = Access::default();
    let mut to = after.len();
    for (axis, &dim) in before.iter().enumerate().rev() {
        let mut size = 1;
        while size < dim {
            to = to.checked_sub(1)?;
            let position = &access[to];
            result[axis].start += position.start * size as i64;
            for (sum, &step) in result[axis].steps.iter_mut().zip(&position.steps) {
                *sum += step * size as u32;
            }
            size *= after[to];
        }
        if size != dim {
            return None;
        }
    }
    Some(result)
}

/// Evaluates chains of elementwise operations in one launch. Make one for each
/// execution.
pub struct Expressions<'a> {
    cones: &'a Cones,
    programs: RefCell<HashMap<ValueId, Option<Program>>>,
    mode: EpilogueMode,
}

impl<'a> Expressions<'a> {
    /// `cones` must be from the graph that is executed.
    pub fn new(cones: &'a Cones) -> Self {
        Self {
            cones,
            programs: RefCell::default(),
            mode: EpilogueMode::Auto,
        }
    }
    /// Override automatic selection for dense projections and UInt8 input fusion.
    pub fn with_epilogues(mut self, mode: EpilogueMode) -> Self {
        self.mode = mode;
        self
    }

    fn select_rows(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<Replacement> {
        if matches!(graph.node(id), Node::ReduceSum { .. })
            && graph.descriptor(id)?.dtype != DType::Float32
        {
            return None;
        }
        // The kernels write 32 bits for each element.
        if !matches!(
            graph.descriptor(id)?.plain()?,
            DType::Float32 | DType::UInt32
        ) {
            return None;
        }
        if rows > 1 {
            // Each part has at most one block per output element, or `MAX_PARTS`. Keep both
            // the linear thread index and grid.x within CUDA limits.
            let output = graph.descriptor(id)?;
            if output.byte_size(rows).ok()? / 4 > i32::MAX as usize {
                return None;
            }
        }
        if let Some(&inputs) = self.cones.byte_products.get(&id) {
            return u8_product::select(graph, id, inputs, rows, mode);
        }
        if let Some(projection) = self.cones.projections.get(&id)
            && let Some(spec) = projection.select(graph, id, rows, mode)
        {
            self.programs.borrow_mut().insert(id, None);
            return Some(spec);
        }
        let mut absorbed = self.cones.absorbed.get(id.index())?.as_deref()?;
        // Empty tensors, and any size that does not fit the kernels.
        u32::try_from(graph.descriptor(id)?.byte_size(1).ok()?)
            .ok()
            .filter(|&bytes| bytes > 0)?;
        while !absorbed.is_empty() {
            let builder = Builder {
                graph,
                root: id,
                absorbed,
                inputs: Vec::new(),
                parts: Vec::new(),
            };
            if let Ok((inputs, program)) = builder.build()
                && inputs.iter().all(|input| {
                    graph
                        .descriptor(*input)
                        .and_then(|ty| ty.byte_size(1).ok())
                        .is_some_and(|bytes| u32::try_from(bytes).is_ok())
                })
            {
                self.programs.borrow_mut().insert(id, Some(program));
                return Some(Replacement {
                    name: "Expression",
                    inputs,
                });
            }
            // Too large: compute the first half on its own.
            absorbed = &absorbed[absorbed.len().div_ceil(2)..];
        }
        None
    }
}

impl Fusion<Device> for Expressions<'_> {
    fn select(&self, graph: &ResolvedGraph<'_>, id: ValueId) -> Option<Replacement> {
        self.select_rows(graph, id, 1, self.mode)
    }

    fn select_batch(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
    ) -> Option<Replacement> {
        self.select_rows(graph, id, rows, self.mode)
    }

    fn select_region(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        // The projection belongs to this root, regardless of output order.
        let mode = if fused {
            EpilogueMode::Fused
        } else if self.cones.projections.contains_key(&id) {
            EpilogueMode::Separate
        } else {
            return None;
        };
        self.select_rows(graph, id, rows, mode)
    }

    fn select_priced(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        fused: bool,
    ) -> Option<Replacement> {
        // For a projection the separate baseline still combines bias and
        // activation. For an expression-only graph it runs each operation.
        let mode = if fused {
            EpilogueMode::Fused
        } else if self
            .cones
            .projections
            .contains_key(graph.graph().outputs().first()?)
        {
            EpilogueMode::Separate
        } else {
            return None;
        };
        self.select_rows(graph, id, rows, mode)
    }

    fn compute(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let result = self.enqueue(device, op, inputs)?;
        tensor_engine_runtime::Device::finish(device)?;
        Ok(result)
    }

    fn enqueue(
        &self,
        device: &mut Device,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        if self.cones.byte_products.contains_key(&op.id) {
            return u8_product::launch(device, op, inputs);
        }
        let programs = self.programs.borrow();
        let program = programs
            .get(&op.id)
            .ok_or_else(|| error(ErrorCode::Internal, "the expression was not selected"))?;
        let Some(program) = program else {
            return self.cones.projections[&op.id].launch(device, op, inputs);
        };
        let out = device.graph_output(op)?;
        let stream = &device.stream;
        let address = |buffer: &GraphBuffer| buffer.values().device_ptr(stream).0;
        for part in &program.parts {
            let mut expression = part.expression;
            expression.out = address(&out);
            if op.rows > 1 {
                // Parts of a concat span only part of each output row.
                // The stride is the entire storage owner, not the part.
                expression.row_step = (op.output.byte_size(1)? / 4) as u32;
                expression.count *= op.rows as u32;
            }
            for (leaf, &index) in expression.leaf[..expression.leaves as usize]
                .iter_mut()
                .zip(&part.inputs)
            {
                leaf.data = address(inputs[index]);
                let operand = &op.operands[index];
                if op.rows > 1 && !operand.is_constant {
                    let bytes = operand.descriptor.byte_size(1)?;
                    leaf.row_step = (if leaf.kind != 0 { bytes } else { bytes / 4 }) as u32;
                }
            }
            let kernels = &device.expression;
            let mut parts = None;
            let (function, count) = if !program.sums {
                let function = if expression.is_chain() {
                    &kernels.chain
                } else {
                    &kernels.map
                };
                (function, expression.count.div_ceil(256))
            } else {
                match Adders::select(expression.count, expression.reduce_len) {
                    Adders::Thread => (&kernels.sum, expression.count.div_ceil(256)),
                    Adders::Warp => (&kernels.warp_sum, expression.count.div_ceil(8)),
                    Adders::Blocks(n) => {
                        parts = Some(n);
                        (&kernels.long_sum, expression.count * n)
                    }
                }
            };
            let failed = |e| driver_error("launch an expression", &e);
            let mut launch = stream.launch_builder(function);
            launch.arg(&expression);
            if let Some(parts) = &parts {
                launch.arg(&mut device.partial_sums).arg(parts);
            }
            // SAFETY: every leaf stays inside of a value of the graph, whose
            // buffer the runtime provides, and the parts cover the output.
            // The stream frees memory in order, after this launch.
            unsafe { launch.launch(blocks(count)) }.map_err(failed)?;
            if let Some(parts) = parts.filter(|&parts| parts > 1) {
                let mut launch = stream.launch_builder(&kernels.join_sums);
                launch
                    .arg(&expression)
                    .arg(&device.partial_sums)
                    .arg(&parts);
                // SAFETY: the launch above wrote the parts, on the same stream.
                unsafe { launch.launch(blocks(expression.count)) }.map_err(failed)?;
            }
        }
        Ok(out)
    }
}

// Two loads followed by a linear chain can stay in registers. Each
// arithmetic step uses the previous result and optionally either load.
// General DAGs, constants and copies use the full interpreter.
impl Expression {
    fn is_chain(&self) -> bool {
        let steps = &self.step[..self.steps as usize];
        self.leaves == 2
            && steps.len() >= 3
            && steps[0].op == LOAD
            && steps[1].op == LOAD
            && steps[2..].iter().enumerate().all(|(i, step)| {
                let available = |r: u8| r < 2 || r as usize == i + 1;
                step.op < LOAD && available(step.a) && (step.op >= 2 || available(step.b))
            })
    }
}
