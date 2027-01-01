//! Lower interior cross-tile dependencies to ordered summary passes.
use crate::{
    BinaryOp, Cardinality, Dim, Graph, GraphBuilder, Node, ReduceOp, ResolvedGraph,
    ShapeConstraint, TensorType, UnaryOp, ValueId,
};

// Slices are already resolved to fixed extents. Rebuild only live operators,
// since inserting summary inputs changes value IDs.
pub(crate) fn rewrite(mut node: Node, ids: &[Option<ValueId>]) -> Option<Node> {
    let remap = |id: &mut ValueId| {
        *id = ids[id.index()]?;
        Some(())
    };
    match &mut node {
        Node::Input { .. } => return None,
        Node::Scalar { .. } => (),
        Node::MatMul { lhs, rhs }
        | Node::Binary { lhs, rhs, .. }
        | Node::Concat { lhs, rhs, .. } => {
            remap(lhs)?;
            remap(rhs)?;
        }
        Node::Conv2d { input, filter, .. } => {
            remap(input)?;
            remap(filter)?;
        }
        Node::Scatter {
            input,
            indices,
            updates,
            ..
        } => {
            remap(input)?;
            remap(indices)?;
            remap(updates)?;
        }
        Node::Gather { input, indices, .. } => {
            remap(input)?;
            remap(indices)?;
        }
        Node::Contains { set, input } => {
            remap(set)?;
            remap(input)?;
        }
        Node::Unary { input, .. }
        | Node::SumPartial { input }
        | Node::ReduceSum { input, .. }
        | Node::Reduce { input, .. }
        | Node::Cumulative { input, .. }
        | Node::Softmax { input }
        | Node::Slice { input, .. }
        | Node::Reshape { input, .. }
        | Node::Transpose { input, .. }
        | Node::Dequantize { input }
        | Node::Convert { input, .. }
        | Node::TopKValues { input, .. }
        | Node::TopKIndices { input, .. } => remap(input)?,
    }
    Some(node)
}

// One batch row at a time. A completed reduction is immutable for all tiles
// of this row. Keep original input slots first for weight cache identities.
fn barrier(
    builder: &mut GraphBuilder,
    stages: &mut Vec<Graph>,
    result: ValueId,
    ty: TensorType,
) -> Option<ValueId> {
    stages.push(builder.clone().finish([result]).ok()?);
    Some(builder.input(ty, Cardinality::Shared))
}

impl ResolvedGraph<'_> {
    /// Ordered single-row passes for interior reductions and vector
    /// softmax. Each pass appends its single output as an immutable input
    /// to subsequent passes. The last graph has the original output order.
    pub fn streaming_stages(&self) -> Option<(Vec<Graph>, Graph)> {
        self.stages(false)
    }

    /// Like streaming_stages, but allow rereading inputs instead of
    /// using the complete output as temporary storage for vector softmax.
    pub fn replay_stages(&self) -> Option<(Vec<Graph>, Graph)> {
        self.stages(true)
    }

    fn stages(&self, replay: bool) -> Option<(Vec<Graph>, Graph)> {
        let ir = self.graph();
        let mut users = vec![0usize; ir.nodes().count()];
        for (id, node) in ir.nodes() {
            if ir.is_required(id) {
                for input in node.operands() {
                    users[input.index()] += 1;
                }
            }
        }
        // A normalized vector times a matrix is a weighted sum along
        // the same axis. Bind a private matrix input by strips so the
        // complete probability vector never has to exist on either side.
        let mut strip = vec![false; users.len()];
        for (id, node) in ir.nodes() {
            if ir.is_required(id)
                && let Node::MatMul { lhs, rhs } = *node
                && matches!(ir.node(lhs), Node::Softmax { .. })
                && ir.cardinality(lhs) == Cardinality::PerRow
                && self.descriptor(lhs)?.rank() == 1
                && matches!(ir.node(rhs), Node::Input { .. })
                && ir.cardinality(rhs) == Cardinality::Shared
                && users[rhs.index()] == 1
                && self.descriptor(rhs)?.rank() == 2
                && self.descriptor(rhs)?.plain() == self.descriptor(lhs)?.plain()
            {
                strip[rhs.index()] = true;
            }
        }
        let mut b = GraphBuilder::new();
        let mut ids = vec![None; users.len()];
        for &id in ir.inputs() {
            let cardinality = if strip[id.index()] {
                Cardinality::PerRow
            } else {
                ir.cardinality(id)
            };
            let mut ty = ir.value_type(id).clone();
            // A later pass may consume just a summary. Keep slot numbers
            // but let it bind a small placeholder for an unused source.
            if replay {
                ty.shape = ShapeConstraint::Unknown;
            }
            ids[id.index()] = Some(b.input(ty, cardinality));
        }
        let mut stages = Vec::new();
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || matches!(node, Node::Input { .. }) {
                continue;
            }
            let mapped = rewrite(self.node(id).clone(), &ids)?;
            let desc = self.descriptor(id)?;
            let interior = users[id.index()] != 0 && ir.cardinality(id) == Cardinality::PerRow;
            let ty = |shape| TensorType::new(desc.dtype, ShapeConstraint::Fixed(shape));
            let value = match mapped {
                Node::MatMul { lhs, rhs } if matches!(node,Node::MatMul{rhs,..} if strip[rhs.index()]) =>
                {
                    let column = b.reshape(lhs, [Dim::Same(0), Dim::Fixed(1)]).ok()?;
                    let products = b.binary(BinaryOp::Mul, column, rhs).ok()?;
                    let local = b.reduce_sum(products, 0).ok()?;
                    let n = *desc.shape.first()?;
                    let global = barrier(&mut b, &mut stages, local, ty(vec![1, n]))?;
                    b.reshape(global, [Dim::Fixed(n)]).ok()?
                }
                Node::ReduceSum { .. } | Node::Reduce { .. } if interior => {
                    let local = b.operator(mapped).ok()?;
                    let global = barrier(&mut b, &mut stages, local, ty(desc.shape.clone()))?;
                    // A graph output must be an operator, not an input.
                    if ir.outputs().contains(&id) {
                        b.reshape(
                            global,
                            desc.shape
                                .iter()
                                .copied()
                                .map(Dim::Fixed)
                                .collect::<Vec<_>>(),
                        )
                        .ok()?
                    } else {
                        global
                    }
                }
                Node::Softmax { input }
                    if (interior || (replay && ir.cardinality(id) == Cardinality::PerRow))
                        && desc.rank() == 1 =>
                {
                    let local = b.reduce(ReduceOp::Max, input, 0).ok()?;
                    let max = barrier(&mut b, &mut stages, local, ty(vec![1]))?;
                    let minus = b.scalar(desc.dtype, -1.).ok()?;
                    let neg = b.binary(BinaryOp::Mul, max, minus).ok()?;
                    let centered = b.binary(BinaryOp::Add, input, neg).ok()?;
                    let exp = b.unary(UnaryOp::Exp, centered).ok()?;
                    let local = b.reduce_sum(exp, 0).ok()?;
                    let sum = barrier(&mut b, &mut stages, local, ty(vec![1]))?;
                    let scale = b.unary(UnaryOp::Reciprocal, sum).ok()?;
                    b.binary(BinaryOp::Mul, exp, scale).ok()?
                }
                _ => b.operator(mapped).ok()?,
            };
            ids[id.index()] = Some(value);
        }
        if stages.is_empty() {
            return None;
        }
        let outputs = ir
            .outputs()
            .iter()
            .map(|id| ids[id.index()])
            .collect::<Option<Vec<_>>>()?;
        Some((stages, b.finish(outputs).ok()?))
    }
}
