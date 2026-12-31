use crate::{BinaryOp, ReduceOp, UnaryOp, ValueId};
use crate::{Cardinality, Dim, Graph, GraphBuilder, Node, ResolvedGraph, ShapeConstraint};
use tensor_engine_core::DType;

/// How a tile output contributes to the declared graph output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileMerge {
    Append,
    Sum,
    /// Merge wide partials and restore the original result type once.
    WideSum(DType),
    Reduce(ReduceOp),
    /// Three consecutive outputs: shifted exponentials, local maximum and sum.
    Softmax,
}

impl ResolvedGraph<'_> {
    /// Build a graph for contiguous leading-axis tiles of the resolved inputs.
    /// Returns the original extent and a graph accepting shorter varying inputs.
    /// Keep shared inputs unchanged. All varying values must preserve
    /// the same leading axis. In particular,
    /// never split a contraction, a reduction axis or the normalization domain.
    pub fn leading_tiles(&self) -> Option<(usize, Graph)> {
        let extent = *self.output_descriptors().first()?.shape.first()?;
        let builder = self.tile_builder(extent, &[])?;
        Some((
            extent,
            builder.finish(self.graph().outputs().to_vec()).ok()?,
        ))
    }

    /// Specialize a graph with terminal reductions or vector softmax.
    /// Interior nodes still have to preserve the leading axis.
    pub fn reduction_tiles(&self) -> Option<(usize, Graph, Vec<TileMerge>)> {
        let ir = self.graph();
        let mut extent = None;
        let mut ends = Vec::new();
        let mut merges = Vec::new();
        for &id in ir.outputs() {
            let (input, merge) = match *self.node(id) {
                Node::ReduceSum { input, axis: 0 } => {
                    let ty = self.descriptor(input)?.plain()?;
                    (
                        input,
                        if ty == DType::Float64 {
                            TileMerge::Sum
                        } else {
                            TileMerge::WideSum(ty)
                        },
                    )
                }
                Node::Reduce { input, axis: 0, op } => (input, TileMerge::Reduce(op)),
                Node::Softmax { input } if self.descriptor(input)?.rank() == 1 => {
                    (input, TileMerge::Softmax)
                }
                _ => {
                    merges.push(TileMerge::Append);
                    continue;
                }
            };
            if !matches!(merge, TileMerge::WideSum(_))
                && !matches!(
                    self.descriptor(input)?.dtype,
                    DType::Float32 | DType::Float64
                )
            {
                return None;
            }
            extent = Some(*self.descriptor(input)?.shape.first()?);
            ends.push(id);
            merges.push(merge);
        }
        let extent = extent?;
        if ir
            .nodes()
            .any(|(v, n)| ir.is_required(v) && n.operands().any(|x| ends.contains(&x)))
        {
            return None;
        }
        let mut builder = self.tile_builder(extent, &ends)?;
        let mut outputs = Vec::new();
        for (&id, &merge) in ir.outputs().iter().zip(&merges) {
            if merge != TileMerge::Softmax {
                outputs.push(id);
                continue;
            }
            let Node::Softmax { input } = *self.node(id) else {
                unreachable!()
            };
            let dtype = self.descriptor(input)?.dtype;
            let max = builder.reduce(ReduceOp::Max, input, 0).ok()?;
            // An all -infinity tile contributes zero mass when another
            // tile has a finite logit. Avoid subtracting -inf from -inf.
            let floor = builder
                .scalar(
                    dtype,
                    if dtype == DType::Float32 {
                        f32::MIN as f64
                    } else {
                        f64::MIN
                    },
                )
                .ok()?;
            let max = builder.binary(BinaryOp::Max, max, floor).ok()?;
            let minus = builder.scalar(dtype, -1.).ok()?;
            let neg = builder.binary(BinaryOp::Mul, max, minus).ok()?;
            let centered = builder.binary(BinaryOp::Add, input, neg).ok()?;
            let numerators = builder.unary(UnaryOp::Exp, centered).ok()?;
            let sum = builder.reduce_sum(numerators, 0).ok()?;
            outputs.extend([numerators, max, sum]);
        }
        Some((extent, builder.finish(outputs).ok()?, merges))
    }

    fn tile_builder(&self, extent: usize, ends: &[ValueId]) -> Option<GraphBuilder> {
        let graph = self;
        let ir = graph.graph();
        let shared = |id| ir.cardinality(id) == Cardinality::Shared;

        if extent < 2 || ir.outputs().iter().copied().any(shared) {
            return None;
        }
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || shared(id) || ends.contains(&id) {
                continue;
            }
            let desc = graph.descriptor(id)?;
            if desc.plain().is_none() || desc.shape.first() != Some(&extent) {
                return None;
            }
            match node {
                Node::Input { .. }
                | Node::Reshape { .. }
                | Node::Unary { .. }
                | Node::Convert { .. } => (),
                Node::MatMul { lhs, rhs }
                    if !shared(*lhs)
                        && shared(*rhs)
                        && graph.descriptor(*lhs)?.rank() >= 2
                        && graph.descriptor(*rhs)?.rank() == 2 => {}
                Node::Binary { .. }
                    if node.operands().all(|v| {
                        let x = graph.descriptor(v).unwrap();
                        if shared(v) {
                            x.rank() < desc.rank() || x.shape.first() == Some(&1)
                        } else {
                            x.rank() == desc.rank()
                        }
                    }) => {}
                Node::Softmax { .. }
                | Node::Cumulative { .. }
                | Node::TopKValues { .. }
                | Node::TopKIndices { .. }
                    if desc.rank() > 1 => {}
                Node::ReduceSum { axis, .. } | Node::Reduce { axis, .. } if *axis > 0 => (),
                Node::Concat { axis, lhs, rhs } if *axis > 0 && !shared(*lhs) && !shared(*rhs) => {}
                Node::Slice { axis, .. } if *axis > 0 => (),
                Node::Transpose { permutation, .. } if permutation.first() == Some(&0) => (),
                _ => return None,
            }
        }
        // Keep value IDs stable and freeze shape-dependent slices to the
        // original extents. Only the leading dimension varies across tiles.
        let mut builder = GraphBuilder::new();
        for (id, _) in ir.nodes() {
            match graph.node(id) {
                Node::Input { .. } => {
                    let mut ty = ir.value_type(id).clone();
                    if ir.is_required(id) && !shared(id) {
                        ty.shape = ShapeConstraint::Unknown;
                    }
                    builder.input(ty, ir.cardinality(id));
                }
                // Replace in place so duplicate exports share one allocation.
                Node::ReduceSum { input, axis: 0 }
                    if ends.contains(&id) && graph.descriptor(*input)?.dtype != DType::Float64 =>
                {
                    builder.operator(Node::SumPartial { input: *input }).ok()?;
                }
                Node::Reshape { input, .. } if ir.is_required(id) && !shared(id) => {
                    let dims = std::iter::once(Dim::Same(0))
                        .chain(
                            graph.descriptor(id)?.shape[1..]
                                .iter()
                                .copied()
                                .map(Dim::Fixed),
                        )
                        .collect::<Vec<_>>();
                    builder.reshape(*input, dims).ok()?;
                }
                node => {
                    builder.operator(node.clone()).ok()?;
                }
            }
        }
        Some(builder)
    }
}
