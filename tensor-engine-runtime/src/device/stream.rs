//! Execute a complete DAG per tile, without materializing cross-tile intermediates.
use super::*;
use tensor_engine_ir::Graph;

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamStats {
    pub tiles: usize,
    /// Maximum number of logical rows per call.
    pub tile_rows: usize,
    /// Maximum leading extent when splitting a tensor within a row.
    pub tile_extent: Option<usize>,
    pub uploaded_bytes: usize,
    pub downloaded_bytes: usize,
    pub peak_bytes: usize,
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
    /// row exceeds the budget, also try its leading tensor axis. Unsupported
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
            largest(rows, |n| fits(self.device, graph, inputs, n, budget))?
        };
        let mut stats = StreamStats {
            tile_rows: count.max(1),
            ..Default::default()
        };
        let mut part = |session: &mut Self,
                        g: &ResolvedGraph<'_>,
                        args: &[TensorBatch<'_>],
                        start: usize,
                        len: usize,
                        units: usize|
         -> Result<(), TensorError> {
            let mut out = outputs
                .iter_mut()
                .zip(g.output_descriptors())
                .map(|(o, d)| {
                    let stride = o.data.byte_len() / units;
                    TensorBatchOutput {
                        descriptor: d.clone(),
                        rows: args.first().map_or(len, |arg| arg.rows),
                        data: o.data.subview(start * stride, len * stride),
                    }
                })
                .collect::<Vec<_>>();
            session.execute(g, args, keys, &mut out, budget)?;
            stats.tiles += 1;
            stats.uploaded_bytes += session.resources.uploaded_bytes;
            stats.downloaded_bytes += session.resources.downloaded_bytes;
            stats.peak_bytes = stats.peak_bytes.max(session.resources.peak_bytes);
            Ok(())
        };
        if count == 0
            && let Some((extent, tile_graph)) = graph.leading_tiles()
        {
            let width = largest(extent, |n| {
                let Some(g) = narrow(&tile_graph, inputs, n) else {
                    return Ok(false);
                };
                let mut args = inputs.to_vec();
                for (&id, arg) in graph.graph().inputs().iter().zip(&mut args) {
                    arg.descriptor = g.descriptor(id).unwrap().clone();
                }
                fits(self.device, &g, &args, 1, budget)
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
                            part(self, g, &args, row * extent + start, len, units)?;
                        }
                    }
                    return Ok(stats);
                }
            }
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
            part(self, graph, &args, start, len, rows)?;
        }
        Ok(stats)
    }
}
