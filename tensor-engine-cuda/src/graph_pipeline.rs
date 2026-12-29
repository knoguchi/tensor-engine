//! Planned Float32 IR replay with budgeted, stream-ordered host transfers.
use super::*;
use crate::strided::Call;
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use tensor_engine_core::BufferView;
use tensor_engine_ir::{Cardinality, Node, ResolvedGraph};
use tensor_engine_runtime::{Device as Runtime, DeviceOp, Operand, dense::Kernel};

/// Per-row inputs in IR input order, omitting shared inputs.
pub struct GraphBatch<'a> {
    pub rows: usize,
    pub inputs: &'a [&'a [f32]],
}

type Buffers = Vec<Option<GraphBuffer>>;

struct Slot {
    graphs: HashMap<usize, CudaGraph>,
    io: Buffers,
}

struct Port {
    node: usize,
    width: usize,
    host: PinnedHostSlice<f32>,
}

/// A resolved Float32 graph with one executable per planned row count and
/// I/O slot. Only the compute stream touches intermediates and constants.
pub struct GraphPipeline<'a> {
    slots: Vec<Slot>,
    _shared: Buffers,
    inputs: Vec<Vec<Port>>,
    outputs: Vec<Port>,
    upload: Arc<CudaStream>,
    download: Arc<CudaStream>,
    device: &'a mut Device,
    bytes: usize,
}

fn invalid(msg: &str) -> TensorError {
    error(ErrorCode::InvalidGraph, msg)
}

fn empty(n: usize) -> Buffers {
    std::iter::repeat_with(|| None).take(n).collect()
}

fn record(
    device: &mut Device,
    graph: &ResolvedGraph<'_>,
    rows: usize,
    owners: &[usize],
    common: &mut Buffers,
    io: &mut Buffers,
) -> Result<(), TensorError> {
    let ir = graph.graph();
    let constant = |id| ir.cardinality(id) == Cardinality::Shared;
    for (id, _) in ir.nodes().filter(|(id, _)| ir.is_required(*id)) {
        let node = graph.node(id);
        if matches!(
            node,
            Node::Input { .. } | Node::Scalar { .. } | Node::Reshape { .. }
        ) {
            continue;
        }
        let dst = owners[id.index()];
        let per_slot = io[dst].is_some();
        let mut out = if per_slot {
            io[dst].take()
        } else {
            common[dst].take()
        }
        .unwrap();
        let args: Vec<_> = node
            .operands()
            .map(|v| Operand {
                descriptor: graph.descriptor(v).unwrap(),
                offset: 0,
                is_constant: constant(v),
            })
            .collect();
        let inputs: Vec<_> = node
            .operands()
            .map(|v| {
                let n = owners[v.index()];
                io[n].as_ref().or(common[n].as_ref()).unwrap()
            })
            .collect();
        let op = DeviceOp {
            id,
            node,
            operands: &args,
            output: graph.descriptor(id).unwrap(),
            rows: if constant(id) { 1 } else { rows },
        };
        let count = op.output.byte_size(op.rows)? / 4;
        if super::graph::select(&op).is_some() {
            let kernel = Kernel::bind(&op, inputs.iter().map(|b| b.byte_len()))?;
            device.dense_into(kernel, &inputs, count as u32, out.values_mut())?;
        } else {
            let call = Call::select(&op)
                .filter(|c| c.workspace() == 0)
                .ok_or_else(|| invalid("unsupported operation in CUDA graph pipeline"))?;
            device.strided_into(call, &op, &inputs, &mut out)?;
        }
        if per_slot {
            io[dst] = Some(out);
        } else {
            common[dst] = Some(out);
        }
    }
    Ok(())
}

impl<'a> GraphPipeline<'a> {
    /// Bind shared inputs in declaration order and capture the requested row
    /// counts. The budget includes constants, intermediates and device I/O.
    /// No uploads of per-row values occur until [Self::run].
    pub fn new(
        device: &'a mut Device,
        graph: &ResolvedGraph<'_>,
        shared: &[&[f32]],
        rows: &[usize],
        budget: usize,
    ) -> Result<Self, TensorError> {
        let mut sizes = rows.to_vec();
        sizes.sort_unstable();
        sizes.dedup();
        if sizes.is_empty()
            || sizes[0] == 0
            || device.stream.context().is_managing_stream_synchronization()
        {
            return Err(invalid(
                "expected positive row counts and a capture-compatible device",
            ));
        }
        let max = *sizes.last().unwrap();
        let ir = graph.graph();
        let n = ir.nodes().count();
        let mut owners: Vec<_> = (0..n).collect();
        let mut widths = vec![0; n];
        let mut bound = vec![None; n];
        let mut constants = shared.iter();
        let mut ins = Vec::new();
        for &id in ir.inputs() {
            if ir.cardinality(id) == Cardinality::Shared {
                let data = *constants
                    .next()
                    .ok_or_else(|| invalid("missing shared input"))?;
                if graph.descriptor(id).unwrap().byte_size(1)? != std::mem::size_of_val(data) {
                    return Err(invalid("wrong shared input length"));
                }
                bound[id.index()] = Some(data);
            } else {
                ins.push(id.index());
            }
        }
        if constants.next().is_some() || ins.is_empty() {
            return Err(invalid("expected per-row inputs and exact shared bindings"));
        }
        let mut dense = false;
        for (id, node) in ir.nodes() {
            let Some(desc) = graph.descriptor(id) else {
                continue;
            };
            if desc.dtype != DType::Float32 || desc.byte_size(1)? == 0 {
                return Err(invalid("expected nonempty Float32 graph values"));
            }
            widths[id.index()] = desc.byte_size(1)? / 4;
            match node {
                Node::Reshape { input, .. } => owners[id.index()] = owners[input.index()],
                Node::MatMul { .. } => dense = true,
                _ => {}
            }
        }
        let outs: Vec<_> = ir.outputs().iter().map(|&v| owners[v.index()]).collect();
        if ir
            .outputs()
            .iter()
            .any(|&v| ir.cardinality(v) == Cardinality::Shared)
        {
            return Err(invalid("expected per-row graph outputs"));
        }
        if outs.iter().any(|v| ins.contains(v)) {
            return Err(invalid("output must come from a computed value"));
        }
        // Count reads of the underlying storage through reshape aliases.
        // Only non-output temporaries can be recycled. The last consumer
        // must precede the writer, including for repeated operands.
        let mut last = vec![0; n];
        for (id, _) in ir.nodes().filter(|(v, _)| ir.is_required(*v)) {
            for operand in graph.node(id).operands() {
                last[owners[operand.index()]] = id.index();
            }
        }
        let mut free_after: Vec<(usize, usize, usize)> = Vec::new();
        let mut common_bytes = 0usize;
        let mut io_width = 0usize;
        let mut allocations = vec![0; n];
        let mut local = vec![false; n];
        for (id, _) in ir.nodes() {
            let i = id.index();
            if owners[i] != i || widths[i] == 0 {
                continue;
            }
            let shared = ir.cardinality(id) == Cardinality::Shared;
            let bytes = graph
                .descriptor(id)
                .unwrap()
                .byte_size(if shared { 1 } else { max })?;
            local[i] = ins.contains(&i) || outs.contains(&i);
            if !local[i] && !matches!(ir.node(id), Node::Input { .. } | Node::Scalar { .. }) {
                if let Some((slot, _, until)) = free_after
                    .iter_mut()
                    .find(|(_, size, until)| *size == bytes && *until < i)
                {
                    *until = last[i];
                    owners[i] = *slot;
                    continue;
                }
                free_after.push((i, bytes, last[i]));
            }
            allocations[i] = bytes;
            if local[i] {
                io_width = io_width.checked_add(bytes / max).ok_or_else(overflow)?;
            } else {
                common_bytes = common_bytes.checked_add(bytes).ok_or_else(overflow)?;
            }
        }
        for i in 0..n {
            owners[i] = owners[owners[i]];
        }
        let mut bytes = common_bytes
            .checked_add(io_width.checked_mul(max).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        if bytes > budget {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "graph pipeline exceeds GPU budget",
            ));
        }
        let mut capacities = vec![max];
        if let Some(&second) = sizes
            .iter()
            .rev()
            .find(|&&r| r <= (budget - bytes) / io_width)
        {
            capacities.push(second);
            bytes += second * io_width;
        }
        device.finish()?;
        let mut common = empty(n);
        for (id, node) in ir.nodes() {
            let i = id.index();
            if local[i] || allocations[i] == 0 {
                continue;
            }
            common[i] = Some(match node {
                Node::Input { .. } => device.upload(BufferView::from_slice(bound[i].unwrap()))?,
                Node::Scalar { value, .. } => {
                    device.upload(BufferView::from_slice(&[*value as f32]))?
                }
                _ => GraphBuffer::uninit(&device.stream, allocations[i])?,
            });
        }
        let mut slots = Vec::new();
        for capacity in capacities {
            let mut io = empty(n);
            for i in 0..n {
                if local[i] {
                    io[i] = Some(GraphBuffer::uninit(
                        &device.stream,
                        widths[i] * 4 * capacity,
                    )?);
                }
            }
            let mut graphs = HashMap::new();
            for &r in sizes.iter().filter(|&&r| r <= capacity) {
                let graph = device.capture(dense, |dev| {
                    record(dev, graph, r, &owners, &mut common, &mut io)
                })?;
                graphs.insert(r, graph);
            }
            slots.push(Slot { graphs, io });
        }
        device.finish()?;
        let ctx = CudaContext::new(device.stream.context().ordinal())
            .map_err(|e| driver_error("transfer context", &e))?;
        if ctx.cu_ctx() != device.stream.context().cu_ctx() {
            return Err(invalid("incompatible transfer context"));
        }
        let stream = || {
            ctx.new_stream()
                .map_err(|e| driver_error("transfer stream", &e))
        };
        let ports = |indices: &[usize], capacity: usize| {
            indices
                .iter()
                .copied()
                .map(|node| {
                    let width = widths[node];
                    // SAFETY: initialize all host words before any DMA or host read.
                    let mut host =
                        unsafe { ctx.alloc_pinned_with_flags::<f32>(width * capacity, 0) }
                            .map_err(|e| driver_error("pin graph I/O", &e))?;
                    host.as_mut_slice()
                        .map_err(|e| driver_error("initialize graph I/O", &e))?
                        .fill(0.);
                    Ok(Port { node, width, host })
                })
                .collect::<Result<Vec<_>, TensorError>>()
        };
        let inputs = slots
            .iter()
            .map(|s| ports(&ins, *s.graphs.keys().max().unwrap()))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            slots,
            _shared: common,
            inputs,
            outputs: ports(&outs, max)?,
            upload: stream()?,
            download: stream()?,
            device,
            bytes,
        })
    }

    /// Planned device bytes excluding allocator and driver overhead.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// Host staging capacity, excluding returned vectors.
    pub fn pinned_bytes(&self) -> usize {
        self.inputs
            .iter()
            .flatten()
            .chain(&self.outputs)
            .map(|p| p.host.len() * 4)
            .sum()
    }
    /// Number of executables recorded during construction.
    pub fn graph_count(&self) -> usize {
        self.slots.iter().map(|s| s.graphs.len()).sum()
    }

    fn stage(&mut self, slot: usize, batch: &GraphBatch<'_>) -> Result<(), TensorError> {
        for (port, &src) in self.inputs[slot].iter_mut().zip(batch.inputs) {
            let data = &mut port
                .host
                .as_mut_slice()
                .map_err(|e| driver_error("stage graph input", &e))?[..src.len()];
            data.copy_from_slice(src);
        }
        Ok(())
    }

    fn send(&mut self, slot: usize, rows: usize) -> Result<(), TensorError> {
        for port in &self.inputs[slot] {
            let data = port
                .host
                .as_slice()
                .map_err(|e| driver_error("read staged input", &e))?;
            self.upload
                .memcpy_htod(
                    &data[..port.width * rows],
                    self.slots[slot].io[port.node]
                        .as_mut()
                        .unwrap()
                        .values_mut(),
                )
                .map_err(|e| driver_error("upload graph input", &e))?;
        }
        Ok(())
    }

    fn collect(&self, rows: usize, dest: &mut Vec<Vec<f32>>) -> Result<(), TensorError> {
        self.download
            .synchronize()
            .map_err(|e| driver_error("finish graph download", &e))?;
        dest.resize_with(self.outputs.len(), Vec::new);
        for (p, dst) in self.outputs.iter().zip(dest) {
            dst.clear();
            dst.extend_from_slice(
                &p.host
                    .as_slice()
                    .map_err(|e| driver_error("read graph output", &e))?[..rows * p.width],
            );
        }
        Ok(())
    }

    /// Return host values in batch, graph output, element order.
    pub fn run(&mut self, batches: &[GraphBatch<'_>]) -> Result<Vec<Vec<Vec<f32>>>, TensorError> {
        let mut results = Vec::new();
        self.run_into(batches, &mut results)?;
        Ok(results)
    }

    /// Reuse host output storage in batch, graph output, element order.
    /// The contents of results are unspecified on failure.
    pub fn run_into(
        &mut self,
        batches: &[GraphBatch<'_>],
        results: &mut Vec<Vec<Vec<f32>>>,
    ) -> Result<(), TensorError> {
        for b in batches {
            if !self.slots[0].graphs.contains_key(&b.rows)
                || b.inputs.len() != self.inputs[0].len()
                || self.inputs[0]
                    .iter()
                    .zip(b.inputs)
                    .any(|(p, x)| x.len() != b.rows * p.width)
            {
                return Err(error(
                    ErrorCode::InputMismatch,
                    "unplanned graph batch or wrong input length",
                ));
            }
        }
        results.resize_with(batches.len(), Vec::new);
        let result = self.execute(batches, results);
        if result.is_err() {
            self.drain();
        }
        result
    }

    fn receive(
        &mut self,
        slot: usize,
        rows: usize,
        dest: &mut Vec<Vec<f32>>,
    ) -> Result<(), TensorError> {
        for p in &mut self.outputs {
            let len = p.width * rows;
            let src = self.slots[slot].io[p.node]
                .as_ref()
                .unwrap()
                .values()
                .slice(..len);
            let dst = p
                .host
                .as_mut_slice()
                .map_err(|e| driver_error("stage graph output", &e))?;
            self.download
                .memcpy_dtoh(&src, &mut dst[..len])
                .map_err(|e| driver_error("download graph output", &e))?;
        }
        self.collect(rows, dest)
    }

    fn execute(
        &mut self,
        batches: &[GraphBatch<'_>],
        results: &mut [Vec<Vec<f32>>],
    ) -> Result<(), TensorError> {
        let mut active = 0;
        let mut pending = None;
        let stream = self.device.stream.clone();
        for (i, b) in batches.iter().enumerate() {
            if pending.is_none() {
                self.stage(active, b)?;
                self.send(active, b.rows)?;
            }
            let other = 1 - active;
            let next = batches.get(i + 1).filter(|next| {
                self.slots
                    .get(other)
                    .is_some_and(|s| s.graphs.contains_key(&next.rows))
            });
            // Fill the alternate pinned input while the current DMA runs.
            if let Some(batch) = next {
                self.stage(other, batch)?;
            }
            self.upload
                .synchronize()
                .map_err(|e| driver_error("wait for graph input", &e))?;
            // Fence both transfers on the previous graph before submitting
            // the current one. Distinct input and result buffers let the
            // two copy engines access the other slot concurrently.
            if next.is_some() {
                self.upload
                    .join(&stream)
                    .map_err(|e| driver_error("wait for previous graph", &e))?;
            }
            if pending.is_some() {
                self.download
                    .join(&stream)
                    .map_err(|e| driver_error("wait for graph output", &e))?;
            }
            self.device.replay(&self.slots[active].graphs[&b.rows])?;
            if let Some(batch) = next {
                self.send(other, batch.rows)?;
            }
            if let Some(rows) = pending.take() {
                self.receive(other, rows, &mut results[i - 1])?;
            }
            if next.is_some() {
                pending = Some(b.rows);
                active = other;
            } else {
                self.download
                    .join(&stream)
                    .map_err(|e| driver_error("wait for final graph", &e))?;
                self.receive(active, b.rows, &mut results[i])?;
            }
        }
        Ok(())
    }

    fn drain(&self) {
        let _ = self.upload.synchronize();
        let _ = self.device.stream.synchronize();
        let _ = self.download.synchronize();
    }
}

impl Drop for GraphPipeline<'_> {
    fn drop(&mut self) {
        self.drain();
    }
}
