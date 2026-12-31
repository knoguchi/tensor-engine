//! Execute a complete DAG per tile, without materializing cross-tile intermediates.
mod host;
pub use host::{HostStreamStats, TileIo};
mod merge;
mod overlap;
use super::*;
use merge::Merge;
pub(super) use overlap::Handoff;
use tensor_engine_ir::{Graph, TileMerge};

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStats {
    pub tiles: usize,
    /// Tiles handed to the terminal CPU stage, including the drain.
    pub consumer_tiles: usize,
    /// Wall time shared by a producer call and the previous CPU consumer.
    /// Includes host work and copies, not a device occupancy measurement.
    pub concurrent_time: Duration,
    pub evictions: usize,
    pub spill_bytes: usize,
    pub reload_bytes: usize,
    /// Completed interior reduction passes, across all logical rows.
    pub summary_passes: usize,
    /// Maximum number of logical rows per call.
    pub tile_rows: usize,
    /// Maximum extent split within a row or a contiguous line.
    pub tile_extent: Option<usize>,
    pub prefetched_input_bytes: usize,
    pub uploaded_bytes: usize,
    pub downloaded_bytes: usize,
    pub peak_bytes: usize,
}

impl StreamStats {
    fn combine(&mut self, s: Self) {
        self.tiles += s.tiles;
        self.consumer_tiles += s.consumer_tiles;
        self.concurrent_time += s.concurrent_time;
        self.summary_passes += s.summary_passes;
        self.tile_extent = self.tile_extent.max(s.tile_extent);
        self.evictions += s.evictions;
        self.spill_bytes += s.spill_bytes;
        self.reload_bytes += s.reload_bytes;
        self.prefetched_input_bytes += s.prefetched_input_bytes;
        self.uploaded_bytes += s.uploaded_bytes;
        self.downloaded_bytes += s.downloaded_bytes;
        self.peak_bytes = self.peak_bytes.max(s.peak_bytes);
    }

    fn add(&mut self, s: &crate::DeviceResources) {
        self.tiles += 1;
        self.evictions += s.evictions;
        self.spill_bytes += s.spill_bytes;
        self.reload_bytes += s.reload_bytes;
        self.prefetched_input_bytes += s.prefetched_input_bytes;
        self.uploaded_bytes += s.uploaded_bytes;
        self.downloaded_bytes += s.downloaded_bytes;
        self.peak_bytes = self.peak_bytes.max(s.peak_bytes);
    }
}

// Count distinct live owners, keeping shared inputs for the next tile.
// Unsupported kernels also need space for their host results. Placement
// still enforces the actual device budget if execution changes this order.
fn fits<D: Device>(
    device: &D,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    rows: usize,
    budget: usize,
    k_tiling: bool,
) -> Result<bool, TensorError> {
    let plan = match Plan::new(graph, rows, inputs, device.converts_matrices()) {
        Err(e) if e.code() == ErrorCode::SizeOverflow => return Ok(false),
        other => other?,
    };
    let ir = graph.graph();
    let kept = |v| matches!(ir.node(v), Node::Input { index } if inputs[*index].is_constant);
    let mut live = 0usize;
    for (id, node) in ir.nodes() {
        let i = id.index();
        if !ir.is_required(id) || plan.storage[i] != id {
            continue;
        }
        if plan.skip[i] && !matches!(node, Node::Input { .. }) {
            continue;
        }
        // A shared host matrix streamed along K never needs to fit as
        // a whole. Keep independent rows together to amortize its upload.
        if k_tiling
            && kept(id)
            && plan.byte_len[i] >= budget
            && ir.nodes().any(|(user, node)| {
                if !ir.is_required(user) || !matches!(node, Node::MatMul { rhs, .. } if *rhs == id)
                {
                    return false;
                }
                // A device may support only plain panels. Ask about the
                // actual tiled product, even if the whole weight exceeds
                // the backend's index range.
                let operands = operands_of(graph, &plan, inputs, node.operands(), None);
                operation(graph, user, &operands, rows).is_ok_and(|op| {
                    crate::tiles::Contraction::plan(device, &op, budget, true).is_some()
                })
            })
        {
            continue;
        }
        if plan.byte_len[i] > budget - live {
            return Ok(false);
        }
        live += plan.byte_len[i];
        if plan.skip[i] {
            continue;
        }
        let (selection, converted) = selection_of(&plan, node).unzip();
        let values = selection
            .into_iter()
            .flatten()
            .chain(node.operands().filter(|_| selection.is_none()));
        let operands = operands_of(graph, &plan, inputs, values, converted.flatten());
        let op = operation(graph, id, &operands, rows)?;
        let workspace = if selection.is_some() {
            device.selected_workspace(&op)
        } else {
            device.workspace(&op)
        };
        if workspace.unwrap_or(0) > budget - live {
            return Ok(false);
        }
        for owner in plan.reads(id, node) {
            if plan.last_use[owner.index()] == i && !kept(owner) {
                live -= plan.byte_len[owner.index()];
            }
        }
    }
    Ok(true)
}

fn largest(
    total: usize,
    mut fits: impl FnMut(usize) -> Result<bool, TensorError>,
) -> Result<usize, TensorError> {
    if fits(total)? {
        return Ok(total);
    }
    let (mut lo, mut hi) = (0, total);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid)? {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(lo)
}

fn narrow<'g>(
    ir: &'g Graph,
    inputs: &[TensorBatch<'_>],
    width: usize,
) -> Option<ResolvedGraph<'g>> {
    let types: Vec<_> = ir
        .inputs()
        .iter()
        .zip(inputs)
        .map(|(&id, b)| {
            let mut d = b.descriptor.clone();
            if ir.is_required(id) && ir.cardinality(id) == Cardinality::PerRow {
                d.shape[0] = width;
            }
            d
        })
        .collect();
    ir.resolve(&types).ok()
}

impl<D: Device> DeviceSession<'_, D> {
    /// Stream independent logical rows through the full graph. If a single
    /// row exceeds the budget, also try compatible tensor axes. Unsupported
    /// splits retain ordinary placement and CPU fallback. As with execute,
    /// discard all outputs on error. Session profile/resources cover the
    /// final tile. The return value covers the complete call.
    pub fn execute_streaming(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
    ) -> Result<StreamStats, TensorError> {
        let budget = budget.min(self.budget_limit);
        let rows = check_outputs(graph, outputs)?;
        check_inputs::<()>(graph, inputs, &[], rows)?;
        if rows == 0 {
            self.execute(graph, inputs, keys, outputs, budget)?;
            return Ok(StreamStats::default());
        }
        let count = if budget == 0 {
            rows
        } else {
            largest(rows, |n| {
                fits(self.device, graph, inputs, n, budget, self.k_tiling)
            })?
        };
        if count > 0
            && count < rows
            && self.tile_overlap
            && self.branch_overlap
            && let Some(stats) = self.overlap_rows(graph, inputs, keys, outputs, budget, rows)?
        {
            return Ok(stats);
        }
        let mut stats = StreamStats {
            tile_rows: count.max(1),
            ..Default::default()
        };
        if count == 0
            && let Some((extent, tile_graph, merges)) = graph
                .leading_tiles()
                .map(|(n, g)| (n, g, vec![TileMerge::Append; outputs.len()]))
                .or_else(|| graph.reduction_tiles())
        {
            let width = largest(extent, |n| {
                let Some(g) = narrow(&tile_graph, inputs, n) else {
                    return Ok(false);
                };
                let mut args = inputs.to_vec();
                for (&id, arg) in graph.graph().inputs().iter().zip(&mut args) {
                    arg.descriptor = g.descriptor(id).unwrap().clone();
                }
                fits(self.device, &g, &args, 1, budget, self.k_tiling)
            })?;
            if width > 0 && width < extent {
                let full = narrow(&tile_graph, inputs, width).unwrap();
                let tail = (extent % width != 0)
                    .then(|| narrow(&tile_graph, inputs, extent % width))
                    .flatten();
                if extent % width == 0 || tail.is_some() {
                    stats.tile_extent = Some(width);
                    let units = rows.checked_mul(extent).ok_or_else(|| {
                        TensorError::new(ErrorCode::SizeOverflow, "stream extent overflow")
                    })?;
                    for row in 0..rows {
                        let mut states = merges
                            .iter()
                            .zip(outputs.iter())
                            .map(|(&kind, o)| {
                                Merge::new(kind, &o.descriptor, extent.div_ceil(width))
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        for start in (0..extent).step_by(width) {
                            let len = width.min(extent - start);
                            let g = if len == width {
                                &full
                            } else {
                                tail.as_ref().unwrap()
                            };
                            let mut args = inputs.to_vec();
                            for (&id, arg) in graph.graph().inputs().iter().zip(&mut args) {
                                let base = if arg.is_constant {
                                    0
                                } else {
                                    row * arg.descriptor.byte_size(1)?
                                };
                                arg.rows = 1;
                                if graph.graph().is_required(id)
                                    && graph.graph().cardinality(id) == Cardinality::PerRow
                                {
                                    let stride = arg.descriptor.byte_size(1)? / extent;
                                    arg.descriptor = g.descriptor(id).unwrap().clone();
                                    arg.data =
                                        arg.data.subview(base + start * stride, len * stride);
                                } else if !arg.is_constant {
                                    arg.data = arg.data.subview(base, arg.descriptor.byte_size(1)?);
                                }
                            }
                            let base = row * extent + start;
                            let mut targets = Vec::new();
                            let mut descs = g.output_descriptors().iter();
                            for (state, o) in states.iter_mut().zip(outputs.iter_mut()) {
                                state.bind(o, &mut descs, base..base + len, units, &mut targets)?;
                            }
                            self.execute(g, &args, keys, &mut targets, budget)?;
                            stats.add(&self.resources);
                            for (state, o) in states.iter_mut().zip(outputs.iter()) {
                                state.collect(&o.descriptor, start == 0)?;
                            }
                        }
                        for (state, o) in states.iter().zip(outputs.iter_mut()) {
                            state.finish(o, row, width)?;
                        }
                    }
                    return Ok(stats);
                }
            }
        }
        if count == 0
            && let Some((vectors, lines, len)) = vector_graph(graph)
        {
            let ty = TensorDescriptor::new(inputs[0].descriptor.dtype, [len]);
            let g = vectors.resolve(std::slice::from_ref(&ty))?;
            let bytes = ty.byte_size(lines)?;
            for row in 0..rows {
                let start = if inputs[0].is_constant {
                    0
                } else {
                    row * bytes
                };
                let x = TensorBatch {
                    descriptor: ty.clone(),
                    rows: lines,
                    is_constant: false,
                    data: inputs[0].data.subview(start, bytes),
                };
                let mut out = outputs
                    .iter_mut()
                    .zip(g.output_descriptors())
                    .map(|(o, d)| {
                        let size = o.data.byte_len() / rows;
                        TensorBatchOutput {
                            descriptor: d.clone(),
                            rows: lines,
                            data: o.data.subview(row * size, size),
                        }
                    })
                    .collect::<Vec<_>>();
                let s = self.execute_streaming(&g, &[x], &[], &mut out, budget)?;
                stats.combine(s);
            }
            return Ok(stats);
        }
        if count == 0
            && let Some(result) = self.axis_stream(graph, inputs, outputs, rows, budget)?
        {
            return Ok(result);
        }
        if count == 0
            && let Some((passes, tail)) = graph.streaming_stages()
        {
            // Resolve all boundaries before any externally visible writes.
            let mut types = inputs
                .iter()
                .map(|a| a.descriptor.clone())
                .collect::<Vec<_>>();
            let mut plans = Vec::new();
            for pass in &passes {
                let plan = pass.resolve(&types)?;
                types.push(plan.output_descriptors()[0].clone());
                plans.push(plan);
            }
            let last = tail.resolve(&types)?;
            let keys = &keys[..keys.len().min(inputs.len())];
            for row in 0..rows {
                let mut original = inputs.to_vec();
                for arg in &mut original {
                    if !arg.is_constant {
                        let bytes = arg.data.byte_len() / rows;
                        arg.data = arg.data.subview(row * bytes, bytes);
                    }
                    arg.rows = 1;
                }
                let mut summaries = Vec::<Scratch>::new();
                fn bindings<'a>(
                    original: &[TensorBatch<'a>],
                    values: &'a [Scratch],
                    types: &[TensorDescriptor],
                ) -> Vec<TensorBatch<'a>> {
                    let mut args = original.to_vec();
                    for (v, d) in values.iter().zip(&types[original.len()..]) {
                        args.push(TensorBatch {
                            descriptor: d.clone(),
                            data: v.view(),
                            rows: 1,
                            is_constant: true,
                        });
                    }
                    args
                }
                for plan in &plans {
                    let args = bindings(&original, &summaries, &types);
                    let descriptor = plan.output_descriptors()[0].clone();
                    let summary =
                        Scratch::compute(&mut Pool::default(), descriptor.byte_size(1)?, |data| {
                            let mut out = [TensorBatchOutput {
                                descriptor,
                                rows: 1,
                                data,
                            }];
                            stats.combine(
                                self.execute_streaming(plan, &args, keys, &mut out, budget)?,
                            );
                            stats.summary_passes += 1;
                            Ok(())
                        })?;
                    summaries.push(summary);
                }
                let mut out = outputs
                    .iter_mut()
                    .map(|o| {
                        let size = o.data.byte_len() / rows;
                        TensorBatchOutput {
                            descriptor: o.descriptor.clone(),
                            rows: 1,
                            data: o.data.subview(row * size, size),
                        }
                    })
                    .collect::<Vec<_>>();
                stats.combine(self.execute_streaming(
                    &last,
                    &bindings(&original, &summaries, &types),
                    keys,
                    &mut out,
                    budget,
                )?);
            }
            return Ok(stats);
        }
        for start in (0..rows).step_by(count.max(1)) {
            let len = count.max(1).min(rows - start);
            let mut args = inputs.to_vec();
            for arg in &mut args {
                arg.rows = len;
                if !arg.is_constant {
                    let stride = arg.data.byte_len() / rows;
                    arg.data = arg.data.subview(start * stride, len * stride);
                }
            }
            let mut out = outputs
                .iter_mut()
                .map(|o| {
                    let stride = o.data.byte_len() / rows;
                    TensorBatchOutput {
                        descriptor: o.descriptor.clone(),
                        rows: len,
                        data: o.data.subview(start * stride, len * stride),
                    }
                })
                .collect::<Vec<_>>();
            self.execute(graph, &args, keys, &mut out, budget)?;
            stats.add(&self.resources);
        }
        Ok(stats)
    }
}

// A single logical row may itself contain many independent long lines.
// Rebind contiguous last-axis calls as a batch of vectors, so even a line
// that cannot fit can use the same cross-tile reduction implementation.
fn vector_graph(graph: &ResolvedGraph<'_>) -> Option<(Graph, usize, usize)> {
    use tensor_engine_ir::{GraphBuilder, ShapeConstraint, TensorType};
    let ir = graph.graph();
    let &[input] = ir.inputs() else {
        return None;
    };
    let shape = &graph.descriptor(input)?.shape;
    if ir.cardinality(input) != Cardinality::PerRow || shape.len() < 2 || shape.contains(&0) {
        return None;
    }
    let (&len, outer) = shape.split_last()?;
    let lines = outer.iter().try_fold(1usize, |x, &n| x.checked_mul(n))?;
    let mut b = GraphBuilder::new();
    let x = b.input(
        TensorType::new(graph.descriptor(input)?.dtype, ShapeConstraint::Unknown),
        Cardinality::PerRow,
    );
    let mut ids = vec![None; ir.nodes().count()];
    ids[input.index()] = Some(x);
    for (id, node) in ir.nodes() {
        if id == input || !ir.is_required(id) {
            continue;
        }
        let value = |v: ValueId| ids[v.index()];
        ids[id.index()] = Some(
            match *node {
                Node::Softmax { input } => b.softmax(value(input)?),
                Node::Unary { op, input } => b.unary(op, value(input)?),
                Node::Binary { op, lhs, rhs } => b.binary(op, value(lhs)?, value(rhs)?),
                Node::ReduceSum { input, axis } if axis == outer.len() => {
                    b.reduce_sum(value(input)?, 0)
                }
                Node::Reduce { input, axis, op } if axis == outer.len() => {
                    b.reduce(op, value(input)?, 0)
                }
                _ => return None,
            }
            .ok()?,
        );
    }
    let results = ir
        .outputs()
        .iter()
        .map(|id| ids[id.index()])
        .collect::<Option<Vec<_>>>()?;
    Some((b.finish(results).ok()?, lines, len))
}
