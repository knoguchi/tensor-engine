//! Host-bounded input and output. All byte offsets are relative to one slot.
mod storage;
use super::*;
use tensor_engine_core::MutableBufferView;

/// Read a complete requested range, or return an error. Repeated reads
/// must reproduce the same bytes. Writes default to contiguous order per output slot.
/// On error discard any prefix already delivered to the sink.
pub trait TileIo {
    fn read(&mut self, input: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError>;
    fn write(&mut self, output: usize, offset: usize, src: &[u8]) -> Result<(), TensorError>;
    /// Opt in to disjoint writes arriving out of order within a slot.
    fn random_writes(&self) -> bool {
        false
    }
    fn cancelled(&self) -> bool {
        false
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct HostStreamStats {
    pub device: StreamStats,
    pub read_bytes: usize,
    pub written_bytes: usize,
    /// Largest conservative tensor reservation, including summaries.
    pub host_reserved_peak: usize,
}

fn overflow() -> TensorError {
    TensorError::new(ErrorCode::SizeOverflow, "host stream byte offset overflow")
}
fn capacity() -> TensorError {
    TensorError::new(
        ErrorCode::ResourceExhausted,
        "no supported tensor tile fits the host budget",
    )
}
fn add(a: usize, b: usize) -> Result<usize, TensorError> {
    a.checked_add(b).ok_or_else(overflow)
}
fn aligned(n: usize) -> Result<usize, TensorError> {
    add(n, 7).map(|v| v & !7)
}

// Count every materialized tensor, including potential CPU fallbacks.
// Reserve extra space for outputs which alias an input or another output.
fn footprint(
    g: &ResolvedGraph<'_>,
    rows: usize,
    merges: &[TileMerge],
) -> Result<usize, TensorError> {
    let ir = g.graph();
    let mut size = 0;
    for (id, node) in ir.nodes() {
        if !ir.is_required(id) && !matches!(node, Node::Input { .. }) {
            continue;
        }
        let count = if ir.cardinality(id) == Cardinality::Shared {
            1
        } else {
            rows
        };
        size = add(size, aligned(g.descriptor(id).unwrap().byte_size(count)?)?)?;
    }
    for (i, d) in g.output_descriptors().iter().enumerate() {
        let bytes = aligned(d.byte_size(rows)?)?;
        size = add(size, bytes)?;
        if matches!(merges.get(i), Some(TileMerge::WideSum(_))) {
            // Two words per partial, at most two more for the accumulator.
            size = add(size, bytes.checked_mul(2).ok_or_else(overflow)?)?;
        } else if !matches!(merges.get(i), None | Some(TileMerge::Append)) {
            // Merge holds a native partial and an f64 accumulator.
            size = add(size, bytes.checked_mul(3).ok_or_else(overflow)?)?;
        }
    }
    Ok(size)
}

struct Block(Vec<u64>, tensor_engine_core::memory::Held);
impl Block {
    fn new(n: usize) -> Result<Self, TensorError> {
        let mut v = Vec::new();
        let words = n.div_ceil(8);
        v.try_reserve_exact(words).map_err(|_| capacity())?;
        v.resize(words, 0);
        Ok(Self(v, hold(Space::Host, words * 8)))
    }
    fn view(&self, n: usize) -> BufferView<'_> {
        BufferView::from_slice(&self.0).subview(0, n)
    }
    fn dst(&mut self, n: usize) -> MutableBufferView<'_> {
        debug_assert!(n <= self.1.bytes());
        MutableBufferView::from_slice(&mut self.0).prefix(n)
    }
}

struct Run<'a> {
    io: &'a mut dyn TileIo,
    stats: HostStreamStats,
    original: Vec<(usize, bool)>,
    gpu: usize,
    host: usize,
    summaries: Vec<Block>,
}

impl Run<'_> {
    fn check(&self) -> Result<(), TensorError> {
        if self.io.cancelled() {
            return Err(TensorError::new(
                ErrorCode::Cancelled,
                "host stream cancelled",
            ));
        }
        Ok(())
    }
    fn available(&self) -> usize {
        self.host - self.summaries.iter().map(|b| b.1.bytes()).sum::<usize>()
    }

    fn fits(
        &self,
        g: &ResolvedGraph<'_>,
        count: usize,
        merges: &[TileMerge],
    ) -> Result<bool, TensorError> {
        match footprint(g, count, merges) {
            Ok(n) => Ok(n <= self.available()),
            Err(e) if e.code() == ErrorCode::SizeOverflow => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn emit(&mut self, index: usize, offset: usize, data: &[u8]) -> Result<(), TensorError> {
        self.check()?;
        self.stats.written_bytes = add(self.stats.written_bytes, data.len())?;
        self.io.write(index, offset, data)
    }

    // A row batch or a range along the leading axis within one row.
    fn tiles<D: Device>(
        &mut self,
        s: &mut DeviceSession<'_, D>,
        full: &ResolvedGraph<'_>,
        tail: Option<&ResolvedGraph<'_>>,
        range: RangePlan<'_>,
        merges: &[TileMerge],
        summary: bool,
    ) -> Result<(), TensorError> {
        let RangePlan {
            axes,
            row,
            extent,
            width,
            split,
        } = range;
        let count = if split { 1 } else { width };
        let bytes = footprint(full, count, merges)?;
        if bytes > self.available() {
            return Err(capacity());
        }
        self.stats.host_reserved_peak = self
            .stats
            .host_reserved_peak
            .max(self.host - self.available() + bytes);
        let mut inputs = full
            .graph()
            .inputs()
            .iter()
            .map(|&id| {
                let shared = full.graph().cardinality(id) == Cardinality::Shared;
                Block::new(full.descriptor(id).unwrap().byte_size(if shared {
                    1
                } else {
                    count
                })?)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // The tile graph returns two planes of words. Sinks and later
        // stages see the original single-plane operator result.
        let mut results = full.output_descriptors().to_vec();
        for (desc, kind) in results.iter_mut().zip(merges) {
            if let TileMerge::WideSum(dtype) = kind {
                desc.dtype = *dtype;
                desc.shape[0] = 1;
            }
        }
        let mut outputs = results
            .iter()
            .map(|d| Block::new(d.byte_size(count)?))
            .collect::<Result<Vec<_>, _>>()?;
        let mut states = merges
            .iter()
            .zip(&results)
            .map(|(&kind, d)| Merge::new(kind, d, 0))
            .collect::<Result<Vec<_>, _>>()?;
        for start in (0..extent).step_by(width) {
            self.check()?;
            let len = width.min(extent - start);
            let g = if split && len < width {
                tail.ok_or_else(capacity)?
            } else {
                full
            };
            let rows = if split { 1 } else { len };
            let ir = g.graph();
            let mut args = Vec::new();
            for (i, (&id, b)) in ir.inputs().iter().zip(&mut inputs).enumerate() {
                let shared = ir.cardinality(id) == Cardinality::Shared;
                let d = g.descriptor(id).unwrap();
                let size = d.byte_size(if shared { 1 } else { rows })?;
                if let Some(plan) = axes {
                    let axis = plan.inputs[i];
                    if ir.is_required(id) && (axis.is_some() || start == 0) {
                        let chunk = axis.map_or(size, |a| {
                            d.shape[a..].iter().product::<usize>() * d.dtype.width()
                        });
                        if chunk > 0 {
                            for (j, dst) in
                                b.dst(size).overwrite_bytes()?.chunks_mut(chunk).enumerate()
                            {
                                let offset = if axis.is_some() {
                                    (j * extent + start) * (chunk / len)
                                } else {
                                    0
                                };
                                if let Some(&(stride, constant)) = self.original.get(i) {
                                    let base = if constant { 0 } else { row * stride };
                                    self.stats.read_bytes = add(self.stats.read_bytes, chunk)?;
                                    self.io.read(i, base + offset, dst)?;
                                    self.check()?;
                                } else {
                                    let src = &self.summaries[i - self.original.len()];
                                    dst.copy_from_slice(
                                        src.view(src.1.bytes())
                                            .subview(offset, chunk)
                                            .as_slice()?,
                                    );
                                }
                            }
                        }
                    }
                } else if ir.is_required(id) && (!shared || start == 0) {
                    if let Some(&(stride, constant)) = self.original.get(i) {
                        let base = if constant { 0 } else { row * stride };
                        let offset = if shared {
                            base
                        } else {
                            base + start * if split { stride / extent } else { stride }
                        };
                        self.stats.read_bytes = add(self.stats.read_bytes, size)?;
                        self.io.read(i, offset, b.dst(size).overwrite_bytes()?)?;
                        self.check()?;
                    } else {
                        b.dst(size).overwrite_bytes()?.copy_from_slice(
                            self.summaries[i - self.original.len()]
                                .view(size)
                                .as_slice()?,
                        );
                    }
                }
                args.push(TensorBatch {
                    descriptor: d.clone(),
                    rows,
                    is_constant: shared,
                    data: b.view(size),
                });
            }
            let mut targets = Vec::new();
            for ((state, d), b) in states
                .iter_mut()
                .zip(g.output_descriptors())
                .zip(&mut outputs)
            {
                let n = d.byte_size(rows)?;
                let data = if merges[targets.len()] == TileMerge::Append {
                    b.dst(n)
                } else {
                    state.partial(n)
                };
                targets.push(TensorBatchOutput {
                    descriptor: d.clone(),
                    rows,
                    data,
                });
            }
            s.execute(g, &args, &[], &mut targets, self.gpu)?;
            self.stats.device.add(&s.resources);
            drop(targets);
            for (i, ((state, d), b)) in states
                .iter_mut()
                .zip(g.output_descriptors())
                .zip(&mut outputs)
                .enumerate()
            {
                if merges[i] == TileMerge::Append {
                    let n = d.byte_size(rows)?;
                    if let Some(plan) = axes {
                        let a = plan.outputs[i].unwrap();
                        let chunk = d.shape[a..].iter().product::<usize>() * d.dtype.width();
                        if chunk > 0 {
                            for (j, src) in b.view(n).as_slice::<u8>()?.chunks(chunk).enumerate() {
                                let offset =
                                    ((row * (n / chunk) + j) * extent + start) * (chunk / len);
                                self.emit(i, offset, src)?;
                            }
                        }
                        continue;
                    }
                    let offset = if split {
                        (row * extent + start) * (n / len)
                    } else {
                        start * d.byte_size(1)?
                    };
                    if !summary {
                        self.emit(i, offset, b.view(n).as_slice()?)?;
                    }
                } else {
                    let d = &results[i];
                    state.collect(d, start == 0)?;
                    if start + len == extent {
                        let n = d.byte_size(1)?;
                        let mut out = TensorBatchOutput {
                            descriptor: d.clone(),
                            rows: 1,
                            data: b.dst(n),
                        };
                        state.finish(&mut out, 0, width)?;
                        if !summary {
                            self.emit(i, row * n, b.view(n).as_slice()?)?;
                        }
                    }
                }
            }
        }
        self.check()?;
        if summary {
            // One immutable output per barrier. Move the allocation rather
            // than creating a second copy at the peak of this pass.
            self.summaries.push(outputs.pop().unwrap());
        }
        Ok(())
    }
}

struct RangePlan<'a> {
    axes: Option<&'a tensor_engine_ir::AxisTiles>,
    row: usize,
    extent: usize,
    width: usize,
    split: bool,
}
// The replay IR relaxes source shape constraints. Dead slots still
// participate in binding validation, but never need the original data.
fn stage_types(g: &Graph, types: &[TensorDescriptor], sources: usize) -> Vec<TensorDescriptor> {
    let mut types = types.to_vec();
    for (&id, d) in g.inputs().iter().zip(&mut types).take(sources) {
        if !g.is_required(id) && d.plain().is_some() {
            d.shape.fill(1);
        }
    }
    types
}

impl Run<'_> {
    fn pass<D: Device>(
        &mut self,
        s: &mut DeviceSession<'_, D>,
        g: &ResolvedGraph<'_>,
        row: usize,
        summary: bool,
    ) -> Result<(), TensorError> {
        let append = vec![TileMerge::Append; g.output_descriptors().len()];
        if self.fits(g, 1, &append)? {
            return self.tiles(
                s,
                g,
                None,
                RangePlan {
                    axes: None,
                    row,
                    width: 1,
                    extent: 1,
                    split: true,
                },
                &append,
                summary,
            );
        }
        if let Some((extent, ir, merges)) = g
            .leading_tiles()
            .map(|(n, t)| (n, t, append))
            .or_else(|| g.reduction_tiles())
        {
            if merges.contains(&TileMerge::Softmax) {
                return Err(capacity());
            }
            let resolve = |n| {
                let mut types = Vec::new();
                for &id in ir.inputs() {
                    let mut d = g.descriptor(id).unwrap().clone();
                    if ir.is_required(id) && ir.cardinality(id) == Cardinality::PerRow {
                        d.shape[0] = n
                    }
                    types.push(d);
                }
                ir.resolve(&types)
            };
            let width = largest(extent, |n| self.fits(&resolve(n)?, 1, &merges))?;
            if width > 0 && !(summary && merges.contains(&TileMerge::Append)) {
                let full = resolve(width)?;
                let tail = (!extent.is_multiple_of(width))
                    .then(|| resolve(extent % width))
                    .transpose()?;
                self.stats.device.tile_extent = self.stats.device.tile_extent.max(Some(width));
                return self.tiles(
                    s,
                    &full,
                    tail.as_ref(),
                    RangePlan {
                        axes: None,
                        row,
                        extent,
                        width,
                        split: true,
                    },
                    &merges,
                    summary,
                );
            }
        }
        if self.axis(s, g, row, 1, summary)? {
            Ok(())
        } else {
            Err(capacity())
        }
    }

    fn axis<D: Device>(
        &mut self,
        s: &mut DeviceSession<'_, D>,
        g: &ResolvedGraph<'_>,
        first: usize,
        rows: usize,
        summary: bool,
    ) -> Result<bool, TensorError> {
        for plan in g.axis_tiles() {
            if plan
                .outputs
                .iter()
                .zip(g.output_descriptors())
                .any(|(a, d)| {
                    a.is_some_and(|a| {
                        summary
                            || (!self.io.random_writes() && d.shape[..a].iter().any(|&n| n != 1))
                    })
                })
            {
                continue;
            }
            let extent = plan.extent;
            let width = largest(extent - 1, |n| {
                let tile = plan.resolve(n)?;
                if !self.fits(&tile, 1, &plan.merges)? {
                    return Ok(false);
                }
                if self.gpu == 0 {
                    return Ok(true);
                }
                let args = plan
                    .graph
                    .inputs()
                    .iter()
                    .map(|&id| TensorBatch {
                        descriptor: tile.descriptor(id).unwrap().clone(),
                        rows: 1,
                        is_constant: plan.graph.cardinality(id) == Cardinality::Shared,
                        data: BufferView::from_bytes(&[]),
                    })
                    .collect::<Vec<_>>();
                fits(s.device, &tile, &args, 1, self.gpu, s.k_tiling)
            })?;
            if width == 0 {
                continue;
            }
            let full = plan.resolve(width)?;
            let tail = (!extent.is_multiple_of(width))
                .then(|| plan.resolve(extent % width))
                .transpose()?;
            self.stats.device.tile_extent = self.stats.device.tile_extent.max(Some(width));
            for row in first..first + rows {
                self.tiles(
                    s,
                    &full,
                    tail.as_ref(),
                    RangePlan {
                        axes: Some(&plan),
                        row,
                        extent,
                        width,
                        split: true,
                    },
                    &plan.merges,
                    summary,
                )?;
            }
            return Ok(true);
        }
        Ok(false)
    }
}

impl<D: Device> DeviceSession<'_, D> {
    /// Run from repeatable byte ranges. The host budget covers tensor
    /// storage, excluding user callbacks, backend-private work and metadata.
    /// A zero device budget selects CPU execution. No full-buffer fallback.
    pub fn execute_host_stream(
        &mut self,
        graph: &ResolvedGraph<'_>,
        rows: usize,
        host_budget: usize,
        device_budget: usize,
        io: &mut dyn TileIo,
    ) -> Result<HostStreamStats, TensorError> {
        if rows == 0 {
            return Ok(HostStreamStats::default());
        }
        let ir = graph.graph();
        let mut original = Vec::new();
        for &id in ir.inputs() {
            let d = graph.descriptor(id).unwrap();
            let shared = ir.cardinality(id) == Cardinality::Shared;
            d.byte_size(if shared { 1 } else { rows })?;
            original.push((d.byte_size(1)?, shared));
        }
        for d in graph.output_descriptors() {
            d.byte_size(rows)?;
        }
        let mut run = Run {
            io,
            original,
            gpu: device_budget.min(self.budget_limit),
            host: host_budget,
            summaries: Vec::new(),
            stats: HostStreamStats::default(),
        };
        run.check()?;
        let append = vec![TileMerge::Append; graph.output_descriptors().len()];
        let mut width = largest(rows, |n| run.fits(graph, n, &append))?;
        if width == 0 && self.k_tiling && run.gpu > 0 && run.product(self, graph, rows)? {
            return Ok(run.stats);
        }
        if width > 0 {
            if run.gpu > 0 {
                let args = ir
                    .inputs()
                    .iter()
                    .map(|&id| TensorBatch {
                        descriptor: graph.descriptor(id).unwrap().clone(),
                        rows: width,
                        is_constant: ir.cardinality(id) == Cardinality::Shared,
                        data: BufferView::from_bytes(&[]),
                    })
                    .collect::<Vec<_>>();
                let device_width = largest(width, |n| {
                    fits(self.device, graph, &args, n, run.gpu, self.k_tiling)
                })?;
                if device_width > 0 {
                    width = device_width
                } else if run.axis(self, graph, 0, rows, false)? {
                    run.stats.device.tile_rows = 1;
                    return Ok(run.stats);
                }
            }
            run.stats.device.tile_rows = width;
            run.tiles(
                self,
                graph,
                None,
                RangePlan {
                    axes: None,
                    row: 0,
                    width,
                    extent: rows,
                    split: false,
                },
                &append,
                false,
            )?;
        } else {
            run.stats.device.tile_rows = 1;
            if let Some((passes, last)) = graph.replay_stages() {
                // A reduction on another dimension can finish within
                // each tile. Avoid storing a full-row summary in that case.
                if run.axis(self, graph, 0, rows, false)? {
                    return Ok(run.stats);
                }
                let mut types = ir
                    .inputs()
                    .iter()
                    .map(|&id| graph.descriptor(id).unwrap().clone())
                    .collect::<Vec<_>>();
                let mut stages = Vec::new();
                for pass in &passes {
                    let stage = pass.resolve(&stage_types(pass, &types, ir.inputs().len()))?;
                    types.push(stage.output_descriptors()[0].clone());
                    stages.push(stage);
                }
                let tail = last.resolve(&stage_types(&last, &types, ir.inputs().len()))?;
                for row in 0..rows {
                    run.summaries.clear();
                    for stage in &stages {
                        run.pass(self, stage, row, true)?;
                        run.stats.device.summary_passes += 1;
                    }
                    run.pass(self, &tail, row, false)?;
                }
            } else {
                for row in 0..rows {
                    run.pass(self, graph, row, false)?;
                }
            }
        }
        Ok(run.stats)
    }
}

// Caller-owned arrays permit out-of-order writes. Use the same gather,
// scatter and partial-merge implementation as bounded host sources.
struct Arrays<'a, 'b, 'c> {
    inputs: &'a [TensorBatch<'b>],
    outputs: &'a mut [TensorBatchOutput<'c>],
}
impl TileIo for Arrays<'_, '_, '_> {
    fn random_writes(&self) -> bool {
        true
    }
    fn read(&mut self, i: usize, offset: usize, dst: &mut [u8]) -> Result<(), TensorError> {
        dst.copy_from_slice(self.inputs[i].data.subview(offset, dst.len()).as_slice()?);
        Ok(())
    }
    fn write(&mut self, i: usize, offset: usize, src: &[u8]) -> Result<(), TensorError> {
        self.outputs[i]
            .data
            .subview(offset, src.len())
            .overwrite_bytes()?
            .copy_from_slice(src);
        Ok(())
    }
}
impl<D: Device> DeviceSession<'_, D> {
    pub(super) fn axis_stream(
        &mut self,
        g: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        rows: usize,
        budget: usize,
    ) -> Result<Option<StreamStats>, TensorError> {
        let mut original = Vec::new();
        for x in inputs {
            original.push((x.descriptor.byte_size(1)?, x.is_constant));
        }
        let mut run = Run {
            io: &mut Arrays { inputs, outputs },
            stats: HostStreamStats::default(),
            original,
            gpu: budget,
            host: usize::MAX,
            summaries: vec![],
        };
        run.stats.device.tile_rows = 1;
        Ok(run
            .axis(self, g, 0, rows, false)?
            .then_some(run.stats.device))
    }
}
