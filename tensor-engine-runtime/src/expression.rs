//! Device-independent recognition and indexing for fused graph kernels.
pub mod stencil;
use crate::Replacement;
use crate::strided::{binary_code, unary_code};
use std::collections::HashMap;
use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{
    BinaryOp, Cardinality, Extent, Graph, MAX_RANK, Node, ResolvedGraph, UnaryOp, ValueId,
};

pub const LEAVES: usize = 8;
const STEPS: usize = 32;
/// The axes of the output, and the one that `reduce_sum` adds up.
const AXES: usize = MAX_RANK + 1;
const SUM_AXIS: usize = MAX_RANK;

const LOAD: u8 = 5;
const CONSTANT: u8 = 6;
/// Converts the bits of a `UInt32`.
const FROM_UINT32: u8 = 14;

/// `Leaf` of the kernels. `data` is filled in at launch.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Leaf {
    pub data: u64,
    pub start: i64,
    pub steps: [u32; MAX_RANK],
    pub reduce_step: u32,
    /// 0 for elements of 32 bits, 1 for `Int8`, and 2 for `UInt8`.
    pub kind: u32,
    pub row_step: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Step {
    pub op: u8,
    pub a: u8,
    pub b: u8,
    /// On step zero, the prefix length for a sum followed by a consumer.
    /// Zero preserves the original single-program kernel ABI.
    pub unused: u8,
    pub constant: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Expression {
    pub out: u64,
    pub out_start: i64,
    pub count: u32,
    pub axes: u32,
    pub leaves: u32,
    pub steps: u32,
    pub reduce_len: u32,
    pub row_step: u32,
    pub dims: [u32; MAX_RANK],
    pub out_steps: [u32; MAX_RANK],
    pub leaf: [Leaf; LEAVES],
    pub step: [Step; STEPS],
}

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
#[derive(Clone)]
pub struct Cones {
    reductions: HashMap<ValueId, ValueId>,
    reduction_fusion: bool,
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

/// Recognize a Float32 matrix product that can consume transposed storage.
///
/// The replacement reads the physical operands. The returned descriptors
/// describe the logical operands after transposition, in left/right order.
/// A true flag means the backend must swap the final two axes on read.
/// Batch axes and externally visible transposes stay materialized.
pub fn transpose_product(
    g: &ResolvedGraph<'_>,
    id: ValueId,
    rows: usize,
) -> Option<(Replacement, [TensorDescriptor; 2], [bool; 2])> {
    let Node::MatMul { lhs, rhs } = *g.node(id) else {
        return None;
    };
    let mut inputs = [lhs, rhs];
    let mut transpose = [false; 2];
    for (side, v) in inputs.iter_mut().enumerate() {
        if let Node::Transpose { input, permutation } = g.node(*v)
            && let [batch @ .., a, b] = permutation.as_slice()
            && *a == batch.len() + 1
            && *b == batch.len()
            && batch.iter().copied().eq(0..batch.len())
            && !g.graph().outputs().contains(v)
        {
            *v = *input;
            transpose[side] = true;
        }
    }
    if !transpose.contains(&true) {
        return None;
    }
    let logical = [g.descriptor(lhs)?.clone(), g.descriptor(rhs)?.clone()];
    // Bound every possible row stride before pruning the original nodes.
    for d in logical.iter().chain([g.descriptor(id)?]) {
        if d.plain() != Some(DType::Float32)
            || d.shape.contains(&0)
            || d.rank() > crate::strided::AXES + 1
            || d.byte_size(rows).ok()? > u32::MAX as usize
        {
            return None;
        }
    }
    Some((
        Replacement {
            name: "TransposeMatMul",
            inputs: inputs.to_vec(),
        },
        logical,
        transpose,
    ))
}

/// Last-axis Float32 RMS normalization. Preserve the scale from the graph
/// and round intermediate results in the same order as the source operators.
#[derive(Clone, Copy, Debug)]
pub struct RmsNorm {
    pub width: usize,
    pub scale: f32,
    pub epsilon: f32,
}

impl RmsNorm {
    /// Recognize `(x * reciprocal(sqrt(sum(x*x) * scale + epsilon))) * weight`.
    /// The weight covers the entire input or broadcasts across the last-axis
    /// vectors. Backend-specific width and dispatch limits apply separately.
    pub fn select(g: &ResolvedGraph<'_>, id: ValueId) -> Option<(Replacement, Self)> {
        use tensor_engine_ir::{
            BinaryOp::{Add, Mul},
            UnaryOp::{Reciprocal, Sqrt},
        };
        let binary = |v, op| match *g.node(v) {
            Node::Binary {
                op: actual,
                lhs,
                rhs,
            } if actual == op => Some((lhs, rhs)),
            _ => None,
        };
        let unary = |v, op| match *g.node(v) {
            Node::Unary { op: actual, input } if actual == op => Some(input),
            _ => None,
        };
        let scalar = |v| match *g.node(v) {
            Node::Scalar {
                dtype: DType::Float32,
                value,
            } => Some(value as f32),
            _ => None,
        };
        let (normalized, weight) = binary(id, Mul)?;
        let (x, inv) = binary(normalized, Mul)?;
        let (mean, eps) = binary(unary(unary(inv, Reciprocal)?, Sqrt)?, Add)?;
        let (sum, scale) = binary(mean, Mul)?;
        let Node::ReduceSum { input, axis } = *g.node(sum) else {
            return None;
        };
        let ty = g.descriptor(x)?;
        let w = g.descriptor(weight)?;
        let width = *ty.shape.last()?;
        if binary(input, Mul)? != (x, x)
            || axis + 1 != ty.rank()
            || ty.shape.contains(&0)
            || ty.plain() != Some(DType::Float32)
            || g.descriptor(id)? != ty
            || w.plain() != Some(DType::Float32)
            || !(w == ty
                || w.shape.last() == Some(&width)
                    && w.byte_size(1).ok()? == width.checked_mul(4)?)
        {
            return None;
        }
        Some((
            Replacement {
                name: "RmsNorm",
                inputs: vec![x, weight],
            },
            Self {
                width,
                scale: scalar(scale)?,
                epsilon: scalar(eps)?,
            },
        ))
    }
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
        // A reduction can disappear only when every reader (including
        // through views) belongs to the same elementwise consumer cone.
        let mut reductions = HashMap::new();
        if graph
            .nodes()
            .any(|(_, n)| matches!(n, Node::ReduceSum { .. }))
        {
            for (root, _) in graph.nodes().filter(|(_, n)| is_elementwise(n)) {
                let Some(post) = &absorbed[root.index()] else {
                    continue;
                };
                let mut cone = post.clone();
                cone.push(root);
                for &id in &cone {
                    for arg in graph.node(id).operands() {
                        let sum = behind_views(graph, arg);
                        if matches!(graph.node(sum), Node::ReduceSum { .. })
                            && Self::is_read_only_in(&cone, graph, &readers, sum)
                        {
                            reductions.insert(root, sum);
                        }
                    }
                }
            }
        }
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
            reductions,
            reduction_fusion: std::env::var_os("TE_DISABLE_REDUCTION_FUSION").as_deref()
                != Some("1".as_ref()),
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
pub struct Program {
    pub parts: Vec<Part>,
    pub sums: bool,
}

pub struct Part {
    pub expression: Expression,
    /// The input of the replacement that each leaf reads.
    pub inputs: [usize; LEAVES],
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

#[derive(Default)]
struct Steps {
    // During post-sum lowering register zero stands for this value.
    sum: Option<ValueId>,
    coordinates: Option<Access>,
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
            ..Default::default()
        };
        self.evaluate(id, &access, &mut steps)?;
        self.finish(steps, region)
    }

    /// Returns the register of the value.
    fn evaluate(&self, id: ValueId, access: &Access, to: &mut Steps) -> Result<u8, Unsupported> {
        let mut access = *access;
        let id = self.look_through(id, &mut access);
        if to.sum == Some(id) {
            if to.coordinates.is_some_and(|prior| prior != access) {
                return Err(Unsupported);
            }
            to.coordinates = Some(access);
            return Ok(0);
        }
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
        let first = usize::from(to.sum.is_some());
        if let Some(register) = to.steps[first..].iter().position(same) {
            let register = register + first;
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

    // Lower the consumer first so views determine the coordinates of
    // the sum. Only the rounded Float32 result crosses the two programs.
    fn reduce_then_map(
        &mut self,
        sum: ValueId,
        access: Access,
        mut region: Region,
    ) -> Result<(), Unsupported> {
        let Node::ReduceSum { input, axis } = *self.graph.graph().node(sum) else {
            return Err(Unsupported);
        };
        if self.dtype(sum) != Some(DType::Float32)
            || self.dtype(input) != Some(DType::Float32)
            || self.shape(input)[axis] == 0
            || u32::try_from(self.shape(input)[axis]).is_err()
            || self.graph.graph().cardinality(sum) != self.graph.graph().cardinality(self.root)
            || self.shape(sum).iter().product::<usize>()
                != self.shape(self.root).iter().product::<usize>()
        {
            return Err(Unsupported);
        }
        let mut post = Steps {
            sum: Some(sum),
            steps: vec![Step::default()],
            ..Default::default()
        };
        let result = self.evaluate(self.root, &access, &mut post)?;
        if result == 0 || result as usize + 1 != post.steps.len() {
            return Err(Unsupported);
        }
        let mut coords = post.coordinates.ok_or(Unsupported)?;
        // A slice followed by a broadcast can restore the original element
        // count while selecting the same sum at several output positions.
        for (i, &dim) in self.shape(self.root).iter().enumerate() {
            if dim > 1 && coords.iter().all(|coord| coord.steps[i] == 0) {
                return Err(Unsupported);
            }
        }
        coords[axis] = Position::default();
        coords[axis].steps[SUM_AXIS] = 1;
        region.to[SUM_AXIS] = self.shape(input)[axis] as i64;
        let mut pre = Steps {
            leaves: post.leaves,
            ..Default::default()
        };
        let last = self.evaluate(input, &coords, &mut pre)?;
        if last as usize + 1 != pre.steps.len() || pre.steps.len() + post.steps.len() - 1 > STEPS {
            return Err(Unsupported);
        }
        pre.steps[0].unused = last + 1;
        for mut step in post.steps.into_iter().skip(1) {
            // Loads address a common leaf table. All other operands are
            // register indices relative to the temporary sum register.
            if !matches!(step.op, LOAD | CONSTANT) {
                step.a += last;
                step.b += last;
            }
            pre.steps.push(step);
        }
        self.finish(pre, region)
    }

    fn build(mut self, consumer: Option<ValueId>) -> Result<(Vec<ValueId>, Program), Unsupported> {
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
        let sums = if let Some(sum) = consumer {
            self.reduce_then_map(sum, access, region)?;
            true
        } else if let Node::ReduceSum { input, axis } = *self.graph.graph().node(root) {
            access[axis] = Position::default();
            access[axis].steps[SUM_AXIS] = 1;
            region.to[SUM_AXIS] = self.shape(input)[axis] as i64;
            let mut steps = Steps {
                leaves: Vec::with_capacity(LEAVES),
                steps: Vec::with_capacity(STEPS),
                ..Default::default()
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

/// Kernel selected for a resolved root. Projection activations are sigmoid,
/// SiLU and square (0, 1 and 2).
pub enum Kernel {
    Expression(Program),
    Projection(u32),
    UInt8MatMul,
}

impl Cones {
    /// Control fusion across Float32 sums independently of ordinary maps.
    pub fn with_reduction_fusion(mut self, enabled: bool) -> Self {
        self.reduction_fusion = enabled;
        self
    }

    pub fn has_projection(&self, id: ValueId) -> bool {
        self.projections.contains_key(&id)
    }

    pub fn select(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<(Replacement, Kernel)> {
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
        if let Some(&inputs) = self.byte_products.get(&id) {
            return select_byte_product(graph, id, inputs, rows, mode)
                .map(|r| (r, Kernel::UInt8MatMul));
        }
        if let Some(projection) = self.projections.get(&id)
            && let Some(spec) = projection.select(graph, id, rows, mode)
        {
            return Some((spec, Kernel::Projection(projection.activation)));
        }
        let mut absorbed = self.absorbed.get(id.index())?.as_deref()?;
        // Empty tensors, and any size that does not fit the kernels.
        u32::try_from(graph.descriptor(id)?.byte_size(1).ok()?)
            .ok()
            .filter(|&bytes| bytes > 0)?;
        if self.reduction_fusion
            && let Some(&sum) = self.reductions.get(&id)
        {
            let mut both = absorbed.to_vec();
            both.extend(self.absorbed[sum.index()].as_deref()?);
            both.sort_unstable_by_key(|v| v.index());
            both.dedup();
            if let Some(pair) = self.lower(graph, id, &both, Some(sum)) {
                return Some(pair);
            }
        }
        while !absorbed.is_empty() {
            if let Some(pair) = self.lower(graph, id, absorbed, None) {
                return Some(pair);
            }
            absorbed = &absorbed[absorbed.len().div_ceil(2)..];
        }
        None
    }

    fn lower(
        &self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        absorbed: &[ValueId],
        consumer: Option<ValueId>,
    ) -> Option<(Replacement, Kernel)> {
        let builder = Builder {
            graph,
            root: id,
            absorbed,
            inputs: Vec::new(),
            parts: Vec::new(),
        };
        if let Ok((inputs, program)) = builder.build(consumer)
            && inputs.iter().all(|input| {
                graph
                    .descriptor(*input)
                    .and_then(|ty| ty.byte_size(1).ok())
                    .is_some_and(|bytes| u32::try_from(bytes).is_ok())
            })
        {
            return Some((
                Replacement {
                    name: if consumer.is_some() {
                        "ReductionExpression"
                    } else {
                        "Expression"
                    },
                    inputs,
                },
                Kernel::Expression(program),
            ));
        }

        None
    }
}

// Two loads followed by a linear chain can stay in registers. Each
// arithmetic step uses the previous result and optionally either load.
// General DAGs, constants and copies use the full interpreter.
impl Expression {
    pub fn is_chain(&self) -> bool {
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

/// Selection policy for dense products with a fused input conversion or epilogue.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum EpilogueMode {
    /// Fuse up to eight output rows. Also fuse bias and activation for K up to 64.
    #[default]
    Auto,
    /// Preserve expression fusion but leave MatMul separate.
    Separate,
    /// Prefer the zero-workspace fused product on every supported shape.
    Fused,
}

impl EpilogueMode {
    /// Default policy for an otherwise eligible projection with m output rows.
    pub fn auto_fuses(m: usize, k: usize) -> bool {
        m <= 8 || k <= 64
    }
}

#[derive(Clone, Copy)]
struct Projection {
    inputs: [ValueId; 3],
    activation: u32,
}

fn binary(g: &Graph, id: ValueId, kind: BinaryOp) -> Option<(ValueId, ValueId)> {
    match *g.node(id) {
        Node::Binary { op, lhs, rhs } if op == kind => Some((lhs, rhs)),
        _ => None,
    }
}

fn scalar_operand(g: &Graph, id: ValueId, kind: BinaryOp, expected: f64) -> Option<ValueId> {
    let (a, b) = binary(g, id, kind)?;
    [(a, b), (b, a)].into_iter().find_map(|(x, c)| {
        matches!(*g.node(c), Node::Scalar{dtype:DType::Float32,value} if value==expected)
            .then_some(x)
    })
}

fn sigmoid(g: &Graph, id: ValueId) -> Option<ValueId> {
    let Node::Unary {
        op: UnaryOp::Reciprocal,
        input,
    } = *g.node(id)
    else {
        return None;
    };
    let exp = scalar_operand(g, input, BinaryOp::Add, 1.)?;
    let Node::Unary {
        op: UnaryOp::Exp,
        input,
    } = *g.node(exp)
    else {
        return None;
    };
    scalar_operand(g, input, BinaryOp::Mul, -1.)
}

impl Projection {
    fn detect(
        g: &Graph,
        id: ValueId,
        absorbed: &[ValueId],
        readers: &[Vec<ValueId>],
    ) -> Option<Self> {
        let (z, activation) = if let Some((a, b)) = binary(g, id, BinaryOp::Mul) {
            if a == b {
                (a, 2)
            } else if sigmoid(g, a) == Some(b) {
                (b, 1)
            } else if sigmoid(g, b) == Some(a) {
                (a, 1)
            } else {
                return None;
            }
        } else {
            (sigmoid(g, id)?, 0)
        };
        // Exposed intermediates and external readers must retain their producer.
        if !absorbed.contains(&z) {
            return None;
        }
        let (a, b) = binary(g, z, BinaryOp::Add)?;
        let (product, bias) = if matches!(g.node(a), Node::MatMul { .. }) {
            (a, b)
        } else {
            (b, a)
        };
        let Node::MatMul { lhs, rhs } = *g.node(product) else {
            return None;
        };
        if readers[product.index()] != [z]
            || g.outputs().contains(&product)
            || g.cardinality(rhs) != Cardinality::Shared
            || g.cardinality(bias) != Cardinality::Shared
            || lhs == rhs
            || lhs == bias
            || rhs == bias
        {
            return None;
        }
        Some(Self {
            inputs: [lhs, rhs, bias],
            activation,
        })
    }

    fn select(
        self,
        graph: &ResolvedGraph<'_>,
        id: ValueId,
        rows: usize,
        mode: EpilogueMode,
    ) -> Option<Replacement> {
        let [x, w, b] = self.inputs;
        let [k, n] = *graph.descriptor(w)?.shape.as_slice() else {
            return None;
        };
        let width = match graph.descriptor(x)?.shape.as_slice() {
            [_] => 1,
            [m, _] => *m,
            _ => return None,
        };
        let m = width.checked_mul(if graph.graph().cardinality(id) == Cardinality::Shared {
            1
        } else {
            rows
        })?;
        // A small output grid and long dot products leave too few tiles
        // to compete with the regular cuBLAS path. See the black sweep.
        if mode == EpilogueMode::Separate
            || (mode == EpilogueMode::Auto && !EpilogueMode::auto_fuses(m, k))
            || k == 0
            || n == 0
            || m == 0
            || m > 65535 * 64
            || k > i32::MAX as usize
            || n > i32::MAX as usize
            || graph.descriptor(b)?.shape != [n]
            || [x, w, b, id].iter().any(|&v| {
                graph
                    .descriptor(v)
                    .is_none_or(|t| t.plain() != Some(DType::Float32))
            })
        {
            return None;
        }
        Some(Replacement {
            name: "MatMulBiasActivation",
            inputs: self.inputs.to_vec(),
        })
    }
}
fn select_byte_product(
    graph: &ResolvedGraph<'_>,
    id: ValueId,
    [x, w]: [ValueId; 2],
    rows: usize,
    mode: EpilogueMode,
) -> Option<Replacement> {
    let a = graph.descriptor(x)?;
    let b = graph.descriptor(w)?;
    let [k, n] = *b.shape.as_slice() else {
        return None;
    };
    let height = match a.shape.as_slice() {
        [_] => 1,
        [m, _] => *m,
        _ => return None,
    };
    let m = height.checked_mul(if graph.graph().cardinality(id) == Cardinality::Shared {
        1
    } else {
        rows
    })?;
    // The tiled kernel saves storage but can lose to conversion + cuBLAS.
    // Only the vector path won across the black sweep.
    if mode == EpilogueMode::Separate
        || (mode == EpilogueMode::Auto && m > 8)
        || a.plain() != Some(DType::UInt8)
        || b.plain() != Some(DType::Float32)
        || graph.graph().cardinality(w) != Cardinality::Shared
        || !(1..=65535 * 64).contains(&m)
        || !(1..=i32::MAX as usize).contains(&k)
        || !(1..=i32::MAX as usize).contains(&n)
    {
        return None;
    }
    Some(Replacement {
        name: "UInt8MatMul",
        inputs: vec![x, w],
    })
}

#[cfg(test)]
mod reduction_tests {
    use super::*;

    fn selected(body: &str, enabled: bool) -> bool {
        let graph: Graph = format!(
            "(graph (per_row x Float32) (let* ((s (reduce_sum (mul x x) 1))) (output {body})))"
        )
        .parse()
        .unwrap();
        let types = [TensorDescriptor::new(DType::Float32, vec![3, 7])];
        let resolved = graph.resolve(&types).unwrap();
        Cones::new(&graph)
            .with_reduction_fusion(enabled)
            .select(&resolved, graph.outputs()[0], 2, EpilogueMode::Auto)
            .is_some_and(|(r, _)| r.name == "ReductionExpression")
    }

    #[test]
    fn private_sum_can_be_used_twice_in_one_expression() {
        assert!(selected("(add s s)", true));
        assert!(!selected("(add s s)", false));
    }

    #[test]
    fn keep_visible_shared_and_broadcast_sums() {
        assert!(!selected("(sqrt s) s", true));
        assert!(!selected("(sqrt s) (mul s 2.0)", true));
        assert!(!selected("(mul x s)", true));
        assert!(!selected("(add (slice s 0 0 1) (slice x 1 0 1))", true));
    }
}
