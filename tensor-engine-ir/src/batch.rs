//! Shape-specialized batching of independent vector projections.
use crate::{
    Cardinality, Dim, Extent, Graph, GraphBuilder, Node, ResolvedGraph, ShapeConstraint, ValueId,
    stages::rewrite,
};
use std::collections::HashMap;
use tensor_engine_core::{DType, Encoding};

impl ResolvedGraph<'_> {
    /// Combine independent Float32 `[K]` or `[1,K]` products with the same
    /// right operand into one `[B,K] x [K,N]` product per dependency level.
    /// Resolve the returned graph with the same input descriptors and reuse
    /// it for those shapes. Input slots and output order are preserved.
    /// Returns None if no rewrite applies. Packing can increase scratch space
    /// and different matrix kernels can change floating-point rounding.
    pub fn auto_batch(&self) -> Option<Graph> {
        let ir = self.graph();
        let mut depth = vec![0usize; ir.nodes().count()];
        let mut levels = vec![Vec::new()];
        let mut groups = HashMap::<(usize, ValueId, Cardinality), Vec<ValueId>>::new();
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || matches!(node, Node::Input { .. }) {
                continue;
            }
            // Only a candidate product raises the level. All producers at
            // level d run before any group that consumes level d.
            let d = node.operands().map(|v| depth[v.index()]).max().unwrap_or(0);
            if let Node::MatMul { lhs, rhs } = *node
                && matches!(self.descriptor(lhs)?.shape.as_slice(), [_] | [1, _])
                && self.descriptor(rhs)?.rank() == 2
                && [lhs, rhs].iter().all(|&v| {
                    self.descriptor(v).is_some_and(|t| {
                        t.dtype == DType::Float32
                            && t.encoding == Encoding::Plain
                            && !t.shape.contains(&0)
                    })
                })
            {
                depth[id.index()] = d + 1;
                if levels.len() == d + 1 {
                    levels.push(Vec::new());
                }
                groups
                    .entry((d, rhs, ir.cardinality(lhs)))
                    .or_default()
                    .push(id);
            } else {
                depth[id.index()] = d;
                levels[d].push(id);
            }
        }
        if groups.values().all(|g| g.len() == 1) {
            return None;
        }
        let mut batches: Vec<_> = groups.into_iter().collect();
        batches.sort_unstable_by_key(|((d, _, _), ids)| (*d, ids[0].index()));
        let mut batches = batches.into_iter().peekable();
        let mut b = GraphBuilder::new();
        let mut ids = vec![None; depth.len()];
        for &id in ir.inputs() {
            let mut ty = ir.value_type(id).clone();
            ty.shape = ShapeConstraint::Fixed(self.descriptor(id)?.shape.clone());
            ids[id.index()] = Some(b.input(ty, ir.cardinality(id)));
        }
        for (d, level) in levels.into_iter().enumerate() {
            for id in level {
                ids[id.index()] = Some(b.operator(rewrite(self.node(id).clone(), &ids)?).ok()?);
            }
            while batches.peek().is_some_and(|((level, _, _), _)| *level == d) {
                let ((_, rhs, _), group) = batches.next()?;
                if let [id] = group.as_slice() {
                    ids[id.index()] =
                        Some(b.operator(rewrite(self.node(*id).clone(), &ids)?).ok()?);
                    continue;
                }
                let rows: Vec<_> = group
                    .iter()
                    .map(|&id| match *ir.node(id) {
                        Node::MatMul { lhs, .. } => lhs,
                        _ => unreachable!(),
                    })
                    .collect();
                let [k, n] = self.descriptor(rhs)?.shape[..] else {
                    return None;
                };
                let packed = if let Some((source, start)) = self.contiguous_rows(&rows) {
                    let x = ids[source.index()]?;
                    if self.descriptor(source)?.shape[0] == rows.len() {
                        x
                    } else {
                        b.slice(x, 0, start, rows.len()).ok()?
                    }
                } else {
                    let mut parts = Vec::new();
                    for &row in &rows {
                        let x = ids[row.index()]?;
                        parts.push(if self.descriptor(row)?.rank() == 1 {
                            b.reshape(x, [Dim::Fixed(1), Dim::Fixed(k)]).ok()?
                        } else {
                            x
                        });
                    }
                    b.concat_many(&parts, 0).ok()?
                };
                let matrix = b.matmul(packed, ids[rhs.index()]?).ok()?;
                for (i, &id) in group.iter().enumerate() {
                    let row = b.slice(matrix, 0, i, 1).ok()?;
                    ids[id.index()] = Some(if self.descriptor(id)?.rank() == 1 {
                        b.reshape(row, [Dim::Fixed(n)]).ok()?
                    } else {
                        row
                    });
                }
            }
        }
        b.finish(
            ir.outputs()
                .iter()
                .map(|id| ids[id.index()])
                .collect::<Option<Vec<_>>>()?,
        )
        .ok()
    }

    fn contiguous_rows(&self, rows: &[ValueId]) -> Option<(ValueId, usize)> {
        let slice = |id| match *self.node(id) {
            Node::Slice {
                input,
                axis: 0,
                start: Extent::Fixed(start),
                len: Extent::Fixed(1),
            } if self.descriptor(input)?.rank() == 2 => Some((input, start)),
            _ => None,
        };
        let (source, start) = slice(rows[0])?;
        for (i, &id) in rows.iter().enumerate() {
            if slice(id)? != (source, start.checked_add(i)?) {
                return None;
            }
        }
        Some((source, start))
    }
}
