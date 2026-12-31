//! A range follows dimension identities through the live DAG. Equal sizes
//! alone do not imply equal axes, including on the two sides of a fork.
use crate::{Graph, GraphBuilder, Node, ResolvedGraph, ShapeConstraint, TileMerge, ValueId};
use tensor_engine_core::{DType, TensorDescriptor, TensorError};

/// One legal single-axis partition, in input and export slot order.
pub struct AxisTiles {
    types: Vec<TensorDescriptor>,
    pub graph: Graph,
    pub extent: usize,
    pub inputs: Vec<Option<usize>>,
    pub outputs: Vec<Option<usize>>,
    pub merges: Vec<TileMerge>,
}
impl AxisTiles {
    pub fn resolve(&self, width: usize) -> Result<ResolvedGraph<'_>, TensorError> {
        let mut types = self.types.clone();
        for (d, &axis) in types.iter_mut().zip(&self.inputs) {
            if let Some(a) = axis {
                d.shape[a] = width;
            }
        }
        self.graph.resolve(&types)
    }
}

impl ResolvedGraph<'_> {
    /// Find connected dimensions. Reject cycles that couple two axes of
    /// the same value, e.g. adding a square matrix to its transpose.
    pub fn axis_tiles(&self) -> Vec<AxisTiles> {
        let ir = self.graph();
        let mut next = 0;
        let dims: Vec<Vec<_>> = ir
            .nodes()
            .map(|(id, _)| {
                let start = next;
                next += self.descriptor(id).map_or(0, TensorDescriptor::rank);
                (start..next).collect()
            })
            .collect();
        let mut consumed = vec![false; dims.len()];
        for (_, node) in ir.nodes().filter(|(id, _)| ir.is_required(*id)) {
            for input in node.operands() {
                consumed[input.index()] = true;
            }
        }
        let mut links = vec![Vec::new(); next];
        let mut blocked = vec![false; next];
        let axes = |id: ValueId| &dims[id.index()];
        for (id, _) in ir.nodes().filter(|(id, _)| ir.is_required(*id)) {
            if self.descriptor(id).unwrap().plain().is_none() {
                return vec![];
            }
            let out = axes(id);
            let mut join = |a: usize, b: usize| {
                links[a].push(b);
                links[b].push(a);
            };
            match self.node(id) {
                Node::Input { .. } | Node::Scalar { .. } => (),
                Node::Transpose { input, permutation } => {
                    for (&d, &p) in out.iter().zip(permutation) {
                        join(d, axes(*input)[p]);
                    }
                }
                Node::Binary { lhs, rhs, .. } => {
                    for &v in [lhs, rhs] {
                        let shape = &self.descriptor(v).unwrap().shape;
                        for ((&a, &size), &b) in
                            axes(v).iter().zip(shape).rev().zip(out.iter().rev())
                        {
                            if size > 1 {
                                join(a, b);
                            }
                        }
                    }
                }
                Node::ReduceSum { input, axis } | Node::Reduce { input, axis, .. } => {
                    for (i, (&a, &b)) in axes(*input).iter().zip(out).enumerate() {
                        if i != *axis {
                            join(a, b);
                        } else if consumed[id.index()] {
                            blocked[a] = true;
                        }
                    }
                }
                Node::Unary { input, .. }
                | Node::Convert { input, .. }
                | Node::Softmax { input }
                | Node::Cumulative { input, .. } => {
                    for (&a, &b) in axes(*input).iter().zip(out) {
                        join(a, b);
                    }
                    if matches!(
                        self.node(id),
                        Node::Softmax { .. } | Node::Cumulative { .. }
                    ) && let Some(&last) = out.last()
                    {
                        blocked[last] = true;
                    }
                }
                Node::MatMul { lhs, rhs } if axes(*lhs).len() == 2 && axes(*rhs).len() == 2 => {
                    join(axes(*lhs)[0], out[0]);
                    join(axes(*rhs)[1], out[1]);
                    blocked[axes(*lhs)[1]] = true;
                    blocked[axes(*rhs)[0]] = true;
                }
                node => {
                    for v in node.operands().chain([id]) {
                        for &a in axes(v) {
                            blocked[a] = true;
                        }
                    }
                }
            }
        }
        let mut plans = Vec::new();
        let mut visited = vec![false; next];
        for &id in ir.inputs().iter().filter(|&&v| ir.is_required(v)) {
            for (&root, &extent) in axes(id).iter().zip(&self.descriptor(id).unwrap().shape) {
                if extent < 2 || visited[root] {
                    continue;
                }
                let mut stack = vec![root];
                let mut component = vec![false; next];
                let mut valid = true;
                while let Some(d) = stack.pop() {
                    if visited[d] {
                        continue;
                    }
                    visited[d] = true;
                    component[d] = true;
                    valid &= !blocked[d];
                    stack.extend(&links[d]);
                }
                if !valid
                    || dims
                        .iter()
                        .any(|ds| ds.iter().filter(|&&d| component[d]).count() > 1)
                {
                    continue;
                }
                let selected = dims
                    .iter()
                    .map(|ds| ds.iter().position(|&d| component[d]))
                    .collect::<Vec<_>>();
                if let Some(plan) = self.partition(extent, &selected) {
                    plans.push(plan);
                }
            }
        }
        plans
    }

    fn partition(&self, extent: usize, selected: &[Option<usize>]) -> Option<AxisTiles> {
        let ir = self.graph();
        let axis = |id: ValueId| selected[id.index()];
        let mut builder = GraphBuilder::new();
        for (id, _) in ir.nodes() {
            match self.node(id) {
                Node::Input { .. } => {
                    let mut ty = ir.value_type(id).clone();
                    if axis(id).is_some() {
                        ty.shape = ShapeConstraint::Unknown;
                    }
                    builder.input(ty, ir.cardinality(id));
                }
                n => {
                    builder.operator(n.clone()).ok()?;
                }
            }
        }
        let mut exports = Vec::new();
        let mut merges = Vec::new();
        let mut partials = vec![None; selected.len()];
        for &id in ir.outputs() {
            let mut export = id;
            let merge = match *self.node(id) {
                Node::ReduceSum { input, axis: a } if axis(input) == Some(a) => {
                    let ty = self.descriptor(input)?.plain()?;
                    if ty == DType::Float64 {
                        TileMerge::Sum
                    } else {
                        // The wide accumulator ABI consumes leading ranges.
                        // Move just the tile, preserving all other lane order.
                        if partials[id.index()].is_none() {
                            let rank = self.descriptor(input)?.rank();
                            let x = if a == 0 {
                                input
                            } else {
                                builder
                                    .transpose(
                                        input,
                                        std::iter::once(a)
                                            .chain((0..rank).filter(|&i| i != a))
                                            .collect::<Vec<_>>(),
                                    )
                                    .ok()?
                            };
                            partials[id.index()] =
                                Some(builder.operator(Node::SumPartial { input: x }).ok()?);
                        }
                        export = partials[id.index()]?;
                        TileMerge::WideSum(ty)
                    }
                }
                Node::Reduce { input, axis: a, op }
                    if axis(input) == Some(a) && self.descriptor(input)?.dtype.is_float() =>
                {
                    TileMerge::Reduce(op)
                }
                _ if axis(id).is_some() => TileMerge::Append,
                _ => return None,
            };
            exports.push(export);
            merges.push(merge);
        }
        Some(AxisTiles {
            extent,
            types: ir
                .inputs()
                .iter()
                .map(|&id| self.descriptor(id).cloned())
                .collect::<Option<_>>()?,
            graph: builder.finish(exports).ok()?,
            inputs: ir.inputs().iter().copied().map(axis).collect(),
            outputs: ir.outputs().iter().copied().map(axis).collect(),
            merges,
        })
    }
}
