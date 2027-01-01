//! Specialize a bounded loop into one DAG before scheduling its products.
use crate::{
    Cardinality, Extent, Graph, GraphBuilder, Limit, Loop, Node, ResolvedGraph, ShapeConstraint,
    Source, ValueId, stages::rewrite,
};
use std::collections::HashMap;
use tensor_engine_core::DType;

impl ResolvedGraph<'_> {
    /// Lower a loop with a known trip count to a single graph. Bind the
    /// original step inputs including initial states. Outputs are the
    /// sampled values in step-major order, then in collect clause order.
    /// Callers with per-step cancellation must keep the original loop.
    /// None means to execute sequentially (including until and no samples).
    pub fn batch_loop(&self, repeat: &Loop, limit: u32) -> Option<Graph> {
        let ir = self.graph();
        let count = ir.nodes().count();
        if limit < 2
            || repeat.until.is_some()
            || matches!(repeat.limit, Limit::Fixed(n) if n!=limit)
            || repeat.next.len() != repeat.states.len()
            || count
                .checked_add(repeat.collect.len())?
                .checked_mul(limit as usize)?
                > 8192
            || !ir
                .nodes()
                .any(|(id, n)| ir.is_required(id) && matches!(n, Node::MatMul { .. }))
        {
            return None;
        }
        let mut b = GraphBuilder::new();
        let mut ids = vec![None; count];
        let mut types = Vec::new();
        let mut per_row = Vec::new();
        for (slot, &id) in ir.inputs().iter().enumerate() {
            let mut ty = ir.value_type(id).clone();
            let desc = self.descriptor(id)?.clone();
            ty.shape = ShapeConstraint::Fixed(desc.shape.clone());
            types.push(desc);
            ids[id.index()] = Some(b.input(ty, ir.cardinality(id)));
            if ir.cardinality(id) == Cardinality::PerRow {
                per_row.push((slot, id))
            }
        }
        let initial = types.clone();
        let states = &per_row[per_row.len().checked_sub(repeat.states.len())?..];
        let mut outputs = Vec::new();
        // Compare each operator with its previous specialization. Equal
        // operands AND equal resolved extents make a value loop invariant.
        let mut previous: Vec<Option<(Node, ValueId)>> = vec![None; count];
        let mut ranges = HashMap::new();
        let mut saved_product = false;
        for tick in 1..=limit {
            let step = ir.resolve(&types).ok()?;
            for (id, node) in ir.nodes() {
                if !ir.is_required(id) || matches!(node, Node::Input { .. }) {
                    continue;
                }
                // Do not remove observable bounds errors from unsampled
                // steps, or change discrete decisions by rounding a GEMM.
                if step.descriptor(id)?.dtype != DType::Float32
                    || !matches!(
                        node,
                        Node::MatMul { .. }
                            | Node::Scalar { .. }
                            | Node::Unary { .. }
                            | Node::Binary { .. }
                            | Node::Slice { .. }
                            | Node::Reshape { .. }
                            | Node::Transpose { .. }
                            | Node::Concat { .. }
                            | Node::ReduceSum { .. }
                            | Node::Reduce { .. }
                            | Node::Softmax { .. }
                            | Node::Cumulative { .. }
                    )
                {
                    return None;
                }
                let mut mapped = rewrite(step.node(id).clone(), &ids)?;
                // A sliding window is a view of the original source.
                // Validate against the shorter intermediate before folding.
                if let Node::Slice {
                    input,
                    axis,
                    start: Extent::Fixed(start),
                    ..
                } = &mut mapped
                    && let Some(&(base, offset)) = ranges.get(&(*input, *axis))
                {
                    *start = start.checked_add(offset)?;
                    *input = base;
                }
                let memo = &mut previous[id.index()];
                let value = if let Some((old, v)) = memo
                    && *old == mapped
                {
                    saved_product |= matches!(node, Node::MatMul { .. });
                    *v
                } else {
                    let v = b.operator(mapped.clone()).ok()?;
                    if let Node::Slice {
                        input,
                        axis,
                        start: Extent::Fixed(start),
                        ..
                    } = mapped
                    {
                        ranges.insert((v, axis), (input, start));
                    }
                    *memo = Some((mapped, v));
                    v
                };
                ids[id.index()] = Some(value);
            }
            if tick.is_multiple_of(repeat.collect_every.get())
                || (repeat.collect_last && tick == limit)
            {
                for &i in &repeat.collect {
                    outputs.push(ids[ir.outputs().get(i)?.index()]?);
                }
            }
            // Read all sources before replacing any state (parallel swaps).
            let next = repeat
                .next
                .iter()
                .map(|src| {
                    let v = match *src {
                        Source::Input(i) => per_row.get(i)?.1,
                        Source::Output(i) => *ir.outputs().get(i)?,
                    };
                    Some((ids[v.index()]?, step.descriptor(v)?.clone()))
                })
                .collect::<Option<Vec<_>>>()?;
            for (&(slot, id), (value, desc)) in states.iter().zip(next) {
                types[slot] = desc;
                ids[id.index()] = Some(value);
            }
        }
        let expanded = b.finish(outputs).ok()?;
        let resolved = expanded.resolve(&initial).ok()?;
        let graph = resolved
            .auto_batch()
            .or_else(|| saved_product.then_some(expanded))?;
        // Bound the expansion independently of the node count. Views
        // count conservatively as materializations.
        let plan = graph.resolve(&initial).ok()?;
        let mut bytes = 0usize;
        for (id, n) in graph.nodes() {
            if graph.is_required(id) && !matches!(n, Node::Input { .. }) {
                bytes = bytes.checked_add(plan.descriptor(id)?.byte_size(1).ok()?)?;
                if bytes > 64 << 20 {
                    return None;
                }
            }
        }
        Some(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Program;
    use tensor_engine_core::TensorDescriptor;

    fn lower(body: &str) -> Option<Graph> {
        let p: Program = format!("(graph (shared w Float32 (2 2)) (per_row x Float32) {body})")
            .parse()
            .unwrap();
        let mut desc = vec![
            TensorDescriptor::new(DType::Float32, [2, 2]),
            TensorDescriptor::new(DType::Float32, [4, 2]),
        ];
        let repeat = p.repeat.unwrap();
        desc.extend(
            repeat
                .states
                .iter()
                .map(|_| TensorDescriptor::new(DType::Float32, [4, 2])),
        );
        p.graph.resolve(&desc).unwrap().batch_loop(&repeat, 4)
    }

    #[test]
    fn sliding_window_preserves_recurrence() {
        let g = lower(
            "(loop 4 ((tail x) (s x))
            (let* ((p (matmul (slice tail 0 0 1) w)) (sum (add s p)))
            (next (slice tail 0 1 (sub (size tail 0) 1)) sum)
            (collect (every 3 last) sum)))",
        )
        .unwrap();
        let mut products = 0;
        let mut sums = 0;
        for (_, node) in g.nodes().filter(|(id, _)| g.is_required(*id)) {
            match node {
                Node::MatMul { lhs, .. } => {
                    assert_eq!(*lhs, g.inputs()[2]);
                    products += 1;
                }
                Node::Binary { .. } => sums += 1,
                Node::Concat { .. } => panic!("unnecessary packing"),
                _ => (),
            }
        }
        assert_eq!((products, sums, g.outputs().len()), (1, 4, 2));
    }

    #[test]
    fn reuse_constant_product_and_decline_dependent_or_conditional_loops() {
        let g = lower("(loop 4 ((s x)) (let* ((p (matmul x w))) (next (add s p)) (collect p)))")
            .unwrap();
        assert_eq!(g.outputs(), [g.outputs()[0]; 4]);
        assert!(lower("(loop 4 ((s x)) (let* ((p (matmul s w))) (next p) (collect p)))").is_none());
        assert!(lower("(loop 4 ((s x)) (let* ((p (matmul x w))) (next s) (until (top_k_indices (reshape p _) 1)) (collect p)))").is_none());
        assert!(lower("(loop 4 ((s x)) (next s) (collect (every 5) (matmul x w)))").is_none());
    }
}
