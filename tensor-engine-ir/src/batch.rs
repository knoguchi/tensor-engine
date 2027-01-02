//! Shape-specialized batching of independent vector projections.
use crate::{
    Cardinality, Dim, Extent, Graph, GraphBuilder, Node, ResolvedGraph, ShapeConstraint, ValueId,
    stages::rewrite,
};
use std::collections::HashMap;
use tensor_engine_core::{DType, Encoding};

/// Costs of a candidate rewrite per logical batch row. These are counts
/// before backend-specific fusion, not measured kernel launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchStages {
    /// Number of original projections replaced minus matrix products emitted.
    pub products_saved: usize,
    /// Payload bytes in newly packed operands. Views do not count.
    pub packed_bytes: usize,
    /// Groups reusing a preceding matrix or a contiguous range of it.
    pub matrix_reuses: usize,
    /// Largest group actually batched.
    pub width: usize,
}

impl ResolvedGraph<'_> {
    /// Combine independent Float32 `[K]` or `[1,K]` products with the same
    /// right operand into one `[B,K] x [K,N]` product per dependency level.
    /// Resolve the returned graph with the same input descriptors and reuse
    /// it for those shapes. Input slots and output order are preserved.
    /// Returns None if no rewrite applies. Packing can increase scratch space
    /// and different matrix kernels can change floating-point rounding.
    pub fn auto_batch(&self) -> Option<Graph> {
        self.lower_batches(usize::MAX, false)
            .map(|(graph, _)| graph)
    }

    /// Specialize independent Float32 vector projections into matrix products
    /// of at most `max_width` rows. Chain compatible products without packing
    /// the previous matrix again. Schedule each chunk with its consumers so
    /// a smaller width can reduce the number of simultaneous intermediates.
    /// Compare candidate lifetimes and packing costs before selecting a graph.
    /// As with [Self::auto_batch], kernel rounding may change.
    pub fn batch_stages(&self, max_width: usize) -> Option<(Graph, BatchStages)> {
        self.lower_batches(max_width, true)
    }

    fn lower_batches(&self, max_width: usize, staged: bool) -> Option<(Graph, BatchStages)> {
        if max_width < 2 {
            return None;
        }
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
        let mut stats = BatchStages::default();
        // Original product ID => matrix in the new graph, row, matrix height.
        let mut origins = vec![None; if staged { depth.len() } else { 0 }];
        for (d, level) in levels.into_iter().enumerate() {
            for id in level {
                ids[id.index()] = Some(b.operator(rewrite(self.node(id).clone(), &ids)?).ok()?);
            }
            while batches.peek().is_some_and(|((level, _, _), _)| *level == d) {
                let ((_, rhs, _), group) = batches.next()?;
                for group in group.chunks(max_width) {
                    if let [id] = group {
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
                    stats.width = stats.width.max(group.len());
                    stats.products_saved = stats.products_saved.checked_add(group.len() - 1)?;
                    let bytes =
                        |cols: usize| group.len().checked_mul(cols)?.checked_mul(size_of::<f32>());
                    bytes(n)?;
                    let packed =
                        if let Some((source, start, height)) = matrix_range(&origins, &rows) {
                            stats.matrix_reuses += 1;
                            if height == rows.len() {
                                source
                            } else {
                                b.slice(source, 0, start, rows.len()).ok()?
                            }
                        } else if let Some((source, start)) = self.contiguous_rows(&rows) {
                            let x = ids[source.index()]?;
                            if self.descriptor(source)?.shape[0] == rows.len() {
                                x
                            } else {
                                b.slice(x, 0, start, rows.len()).ok()?
                            }
                        } else {
                            stats.packed_bytes = stats.packed_bytes.checked_add(bytes(k)?)?;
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
                        if staged {
                            origins[id.index()] = Some((matrix, i, group.len()));
                        }
                        let row = b.slice(matrix, 0, i, 1).ok()?;
                        ids[id.index()] = Some(if self.descriptor(id)?.rank() == 1 {
                            b.reshape(row, [Dim::Fixed(n)]).ok()?
                        } else {
                            row
                        });
                    }
                }
            }
        }
        let graph = b
            .finish(
                ir.outputs()
                    .iter()
                    .map(|id| ids[id.index()])
                    .collect::<Option<Vec<_>>>()?,
            )
            .ok()?;
        Some((if staged { schedule(&graph)? } else { graph }, stats))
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

// A permutation, duplicate or cross-chunk selection must pack in the
// original consumer order. A single contiguous subrange needs only a view.
fn matrix_range(
    origins: &[Option<(ValueId, usize, usize)>],
    rows: &[ValueId],
) -> Option<(ValueId, usize, usize)> {
    let (source, start, height) = origins.get(rows[0].index()).copied()??;
    for (i, row) in rows.iter().enumerate() {
        if origins[row.index()] != Some((source, start.checked_add(i)?, height)) {
            return None;
        }
    }
    Some((source, start, height))
}

// Postorder from the outputs closes a producer/consumer chain before
// starting another chunk. Do not recurse on the host stack for long loops.
// Drop row views that disappeared when a consumer reused a whole matrix.
fn schedule(graph: &Graph) -> Option<Graph> {
    let mut b = GraphBuilder::new();
    let mut ids = vec![None; graph.nodes().count()];
    for &id in graph.inputs() {
        ids[id.index()] = Some(b.input(graph.value_type(id).clone(), graph.cardinality(id)));
    }
    let mut stack = Vec::new();
    let mut outputs = Vec::new();
    for &output in graph.outputs() {
        stack.push((output, false));
        while let Some((id, ready)) = stack.pop() {
            if ids[id.index()].is_some() {
                continue;
            }
            let node = graph.node(id);
            if ready {
                ids[id.index()] = Some(b.operator(rewrite(node.clone(), &ids)?).ok()?);
            } else {
                stack.push((id, true));
                let start = stack.len();
                stack.extend(node.operands().map(|v| (v, false)));
                stack[start..].reverse();
            }
        }
        outputs.push(ids[output.index()]?);
    }
    b.finish(outputs).ok()
}

impl ResolvedGraph<'_> {
    /// Combine independent Float32 products W_i X (axis 0) or X W_i (axis 1).
    /// Weights must be shared input matrices or consecutive slices of one
    /// shared matrix along the packing axis. A group may have unequal output
    /// widths. Keeping the same input slots allows existing weight keys to
    /// survive graph specialization. The caller should price concatenations
    /// and output slices before selecting this graph.
    pub fn shared_input_products(&self, max_width: usize) -> Option<(Graph, BatchStages)> {
        if max_width < 2 {
            return None;
        }
        let ir = self.graph();
        let mut groups =
            HashMap::<(ValueId, usize, Option<ValueId>), Vec<(ValueId, ValueId)>>::new();
        for (id, node) in ir.nodes() {
            let Node::MatMul { lhs, rhs } = *node else {
                continue;
            };
            if !ir.is_required(id)
                || ![lhs, rhs].iter().all(|&v| {
                    self.descriptor(v).is_some_and(|t| {
                        t.plain() == Some(DType::Float32) && t.rank() == 2 && !t.shape.contains(&0)
                    })
                })
            {
                continue;
            }
            for (axis, weight, x) in [(0, lhs, rhs), (1, rhs, lhs)] {
                if ir.cardinality(weight) == Cardinality::Shared
                    && ir.cardinality(x) == Cardinality::PerRow
                {
                    let bank = match *self.node(weight) {
                        Node::Input { .. } => None,
                        Node::Slice {
                            input,
                            axis: a,
                            start: Extent::Fixed(_),
                            ..
                        } if a == axis && matches!(self.node(input), Node::Input { .. }) => {
                            Some(input)
                        }
                        _ => continue,
                    };
                    groups
                        .entry((x, axis, bank))
                        .or_default()
                        .push((id, weight));
                }
            }
        }
        // All weights are graph inputs. When the first product becomes ready,
        // the entire group is ready, even if an early result has a consumer
        // before the last product in source order.
        let mut starts = HashMap::new();
        let offset = |w| match *self.node(w) {
            Node::Slice {
                start: Extent::Fixed(i),
                ..
            } => i,
            _ => 0,
        };
        for (&key @ (_, axis, bank), group) in &mut groups {
            // Restore source order even when the graph consumed a later
            // projection first. Gaps or overlaps must never change the data.
            if bank.is_some() {
                group.sort_by_key(|&(_, w)| offset(w));
            }
            let mut rest = group.as_slice();
            while !rest.is_empty() {
                let mut count = 1;
                while count < rest.len().min(max_width) {
                    let prev = rest[count - 1].1;
                    if bank.is_some()
                        && offset(prev).checked_add(self.descriptor(prev)?.shape[axis])?
                            != offset(rest[count].1)
                    {
                        break;
                    }
                    count += 1;
                }
                let (chunk, tail) = rest.split_at(count);
                if count > 1 {
                    let first = chunk.iter().map(|(id, _)| *id).min_by_key(|v| v.index())?;
                    starts.insert(first, (key, chunk));
                }
                rest = tail;
            }
        }
        if starts.is_empty() {
            return None;
        }
        let mut b = GraphBuilder::new();
        let mut ids = vec![None; ir.nodes().count()];
        for &id in ir.inputs() {
            let mut ty = ir.value_type(id).clone();
            ty.shape = ShapeConstraint::Fixed(self.descriptor(id)?.shape.clone());
            ids[id.index()] = Some(b.input(ty, ir.cardinality(id)));
        }
        let mut stats = BatchStages::default();
        for (id, node) in ir.nodes() {
            if !ir.is_required(id) || ids[id.index()].is_some() {
                continue;
            }
            let Some(&((x, axis, source), group)) = starts.get(&id) else {
                ids[id.index()] = Some(b.operator(rewrite(node.clone(), &ids)?).ok()?);
                continue;
            };
            let bank = if let Some(source) = source {
                stats.matrix_reuses += 1;
                let start = offset(group[0].1);
                let last = group.last()?.1;
                let end = offset(last).checked_add(self.descriptor(last)?.shape[axis])?;
                let bank = ids[source.index()]?;
                if start == 0 && end == self.descriptor(source)?.shape[axis] {
                    bank
                } else {
                    b.slice(bank, axis, start, end - start).ok()?
                }
            } else {
                let parts = group
                    .iter()
                    .map(|(_, w)| ids[w.index()])
                    .collect::<Option<Vec<_>>>()?;
                b.concat_many(&parts, axis).ok()?
            };
            let x = ids[x.index()]?;
            let product = if axis == 0 {
                b.matmul(bank, x)
            } else {
                b.matmul(x, bank)
            }
            .ok()?;
            let mut start = 0usize;
            for &(out, weight) in group {
                let t = self.descriptor(weight)?;
                let len = t.shape[axis];
                ids[out.index()] = Some(b.slice(product, axis, start, len).ok()?);
                start = start.checked_add(len)?;
                if source.is_none() {
                    stats.packed_bytes = stats.packed_bytes.checked_add(t.byte_size(1).ok()?)?;
                }
            }
            stats.products_saved += group.len() - 1;
            stats.width = stats.width.max(group.len());
        }
        let graph = b
            .finish(
                ir.outputs()
                    .iter()
                    .map(|id| ids[id.index()])
                    .collect::<Option<Vec<_>>>()?,
            )
            .ok()?;
        Some((schedule(&graph)?, stats))
    }
}
