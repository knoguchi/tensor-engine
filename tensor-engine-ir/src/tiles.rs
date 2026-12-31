use crate::{Cardinality, Dim, Graph, GraphBuilder, Node, ResolvedGraph, ShapeConstraint};
use tensor_engine_core::DType;

impl ResolvedGraph<'_> {
    /// Build a graph for contiguous leading-axis tiles of the resolved inputs.
    /// Returns the original extent and a graph accepting shorter varying inputs.
    /// Keep shared inputs unchanged. All varying values must preserve
    /// the same leading axis. In particular,
    /// never split a contraction, a reduction axis or the normalization domain.
    pub fn leading_tiles(&self) -> Option<(usize, Graph)> {
        let graph = self;
        let ir = graph.graph();
        let shared = |id| ir.cardinality(id) == Cardinality::Shared;
        let extent = *graph.output_descriptors().first()?.shape.first()?;
        if extent < 2 || ir.outputs().iter().copied().any(shared) {
            return None;
        }
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || shared(id) {
                continue;
            }
            let desc = graph.descriptor(id)?;
            if desc.dtype == DType::Q8_0 || desc.shape.first() != Some(&extent) {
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
        Some((extent, builder.finish(ir.outputs().to_vec()).ok()?))
    }
}
