//! Planned floating-point IR replay with budgeted, stream-ordered host transfers.
use super::*;
use cudarc::driver::DeviceRepr;
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use tensor_engine_core::{BufferView, Element};
use tensor_engine_ir::{Cardinality, Node, ResolvedGraph};
use tensor_engine_runtime::strided::Call;
use tensor_engine_runtime::{
    Allocation, BufferPlan, Device as Runtime, DeviceOp, Operand, dense::Kernel,
};

/// Per-row inputs in IR input order, omitting shared inputs.
pub struct GraphBatch<'a, T = f32> {
    pub rows: usize,
    pub inputs: &'a [&'a [T]],
}

type Buffers = Vec<Option<GraphBuffer>>;

/// Fixed-address CUDA executables indexed by logical row count for one
/// buffer set. Each entry can contain both backend and custom kernels.
#[derive(Default)]
pub struct RowGraphs {
    entries: HashMap<usize, CudaGraph>,
}

impl RowGraphs {
    /// Capture one shape on a dedicated nonblocking stream. Submit only
    /// capture-compatible operations. Replacement commits after instantiation.
    pub fn capture(
        &mut self,
        rows: usize,
        stream: &Arc<CudaStream>,
        submit: impl FnOnce() -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        if rows == 0 {
            return Err(invalid("empty graph shape"));
        }
        let graph = super::graph::capture_stream(stream, submit)?;
        self.entries.insert(rows, graph);
        Ok(())
    }

    pub fn contains(&self, rows: usize) -> bool {
        self.entries.contains_key(&rows)
    }
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, rows: usize) -> Result<&CudaGraph, TensorError> {
        self.entries
            .get(&rows)
            .ok_or_else(|| invalid("uncaptured graph shape"))
    }

    /// Replay on the stream used for capture.
    ///
    /// # Safety
    /// Keep every recorded pointer valid, with compatible contents, until
    /// completion. Order conflicting accesses, including shared scratch.
    pub unsafe fn launch(&self, rows: usize) -> Result<(), TensorError> {
        self.get(rows)?
            .launch()
            .map_err(|e| driver_error("launch CUDA graph", &e))
    }
}

struct Slot {
    graphs: RowGraphs,
    io: Buffers,
}

struct Port<T: DeviceRepr> {
    node: usize,
    width: usize,
    host: PinnedHostSlice<T>,
}

/// A homogeneous Float32 or Float64 graph with one executable per planned row count and
/// I/O slot. Only the compute stream touches intermediates and constants.
pub struct GraphPipeline<'a, T: DeviceRepr = f32> {
    slots: Vec<Slot>,
    _shared: Buffers,
    inputs: Vec<Vec<Port<T>>>,
    outputs: Vec<Port<T>>,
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
    plan: &BufferPlan,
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
        let dst = plan.binding(id).index();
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
                is_converted: false,
            })
            .collect();
        let inputs: Vec<_> = node
            .operands()
            .map(|v| {
                let n = plan.binding(v).index();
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
        if super::graph::select(&op).is_some() {
            let count = op.output.byte_size(op.rows)? / 4;
            let kernel = Kernel::bind(&op, inputs.iter().map(|b| b.byte_len()))?;
            device.dense_into(kernel, &inputs, count as u32, out.values_mut())?;
        } else {
            let call = Call::select_with_float64(&op)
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
        Self::build(device, graph, shared, rows, budget)
    }
}

impl<'a> GraphPipeline<'a, f64> {
    /// Capture a Float64 graph, retaining doubles in host staging and on the GPU.
    pub fn new_f64(
        device: &'a mut Device,
        graph: &ResolvedGraph<'_>,
        shared: &[&[f64]],
        rows: &[usize],
        budget: usize,
    ) -> Result<Self, TensorError> {
        Self::build(device, graph, shared, rows, budget)
    }
}

impl<'a, T: DeviceRepr + Element + Default + cudarc::driver::ValidAsZeroBits> GraphPipeline<'a, T> {
    fn build(
        device: &'a mut Device,
        graph: &ResolvedGraph<'_>,
        shared: &[&[T]],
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
        let plan = BufferPlan::new(graph, max)?;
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
            if desc.plain() != Some(T::DTYPE) || desc.byte_size(1)? == 0 {
                return Err(invalid(
                    "expected nonempty graph values matching the pipeline type",
                ));
            }
            widths[id.index()] = desc.byte_size(1)? / size_of::<T>();
            dense |= matches!(node, Node::MatMul { .. });
        }
        let outs: Vec<_> = ir
            .outputs()
            .iter()
            .map(|&v| plan.binding(v).index())
            .collect();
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
        let io_width = plan.io_bytes_per_row();
        let mut bytes = plan.bytes(max)?;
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
        // Bind all addresses before the first capture. Each graph borrows
        // its lane's I/O and the same ordered scratch until pipeline drop.
        let mut common = empty(n);
        let mut slots: Vec<_> = capacities
            .iter()
            .map(|_| Slot {
                graphs: RowGraphs::default(),
                io: empty(n),
            })
            .collect();
        for &(id, allocation) in plan.allocations() {
            let i = id.index();
            match allocation {
                Allocation::Common(size) => {
                    common[i] = Some(match ir.node(id) {
                        Node::Input { .. } => {
                            device.upload(BufferView::from_slice(bound[i].unwrap()))?
                        }
                        Node::Scalar {
                            value,
                            dtype: DType::Float64,
                        } => device.upload(BufferView::from_slice(&[*value]))?,
                        Node::Scalar { value, .. } => {
                            device.upload(BufferView::from_slice(&[*value as f32]))?
                        }
                        _ => GraphBuffer::uninit(&device.stream, size)?,
                    });
                }
                Allocation::Io(width) => {
                    for (slot, &capacity) in slots.iter_mut().zip(&capacities) {
                        slot.io[i] = Some(GraphBuffer::uninit(&device.stream, width * capacity)?);
                    }
                }
            }
        }
        let mut recorder = device.recorder(dense)?;
        let capture_stream = recorder.stream();
        for (slot, capacity) in slots.iter_mut().zip(capacities) {
            for &r in sizes.iter().filter(|&&r| r <= capacity) {
                slot.graphs.capture(r, &capture_stream, || {
                    recorder.submit(|dev| record(dev, graph, r, &plan, &mut common, &mut slot.io))
                })?;
            }
        }
        drop(recorder);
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
                    let mut host = unsafe { ctx.alloc_pinned_with_flags::<T>(width * capacity, 0) }
                        .map_err(|e| driver_error("pin graph I/O", &e))?;
                    host.as_mut_slice()
                        .map_err(|e| driver_error("initialize graph I/O", &e))?
                        .fill(T::default());
                    Ok(Port { node, width, host })
                })
                .collect::<Result<Vec<_>, TensorError>>()
        };
        let inputs = slots
            .iter()
            .map(|s| ports(&ins, *s.graphs.entries.keys().max().unwrap()))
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
            .map(|p| p.host.len() * size_of::<T>())
            .sum()
    }
    /// Number of executables recorded during construction.
    pub fn graph_count(&self) -> usize {
        self.slots.iter().map(|s| s.graphs.count()).sum()
    }

    fn stage(&mut self, slot: usize, batch: &GraphBatch<'_, T>) -> Result<(), TensorError> {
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
            let len = port.width * rows;
            let words = self.slots[slot].io[port.node]
                .as_mut()
                .unwrap()
                .values_mut();
            // SAFETY: the constructor checks homogeneous f32/f64 descriptors.
            // CUDA allocations are aligned and cover this slot's full capacity.
            let mut dst = unsafe { words.transmute_mut::<T>(len) }
                .ok_or_else(|| invalid("short input slot"))?;
            #[cfg(te_rocm)]
            // SAFETY: the pipeline owns both slots and drains before reuse or drop.
            let sent = unsafe { self.upload.enqueue_staged(&data[..len], &mut dst) };
            #[cfg(not(te_rocm))]
            let sent = self.upload.memcpy_htod(&data[..len], &mut dst);
            sent.map_err(|e| driver_error("upload graph input", &e))?;
        }
        Ok(())
    }

    fn collect(&self, rows: usize, dest: &mut Vec<Vec<T>>) -> Result<(), TensorError> {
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
    pub fn run(&mut self, batches: &[GraphBatch<'_, T>]) -> Result<Vec<Vec<Vec<T>>>, TensorError> {
        let mut results = Vec::new();
        self.run_into(batches, &mut results)?;
        Ok(results)
    }

    /// Reuse host output storage in batch, graph output, element order.
    /// The contents of results are unspecified on failure.
    pub fn run_into(
        &mut self,
        batches: &[GraphBatch<'_, T>],
        results: &mut Vec<Vec<Vec<T>>>,
    ) -> Result<(), TensorError> {
        for b in batches {
            if !self.slots[0].graphs.contains(b.rows)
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
        dest: &mut Vec<Vec<T>>,
    ) -> Result<(), TensorError> {
        for p in &mut self.outputs {
            let len = p.width * rows;
            let words = self.slots[slot].io[p.node].as_ref().unwrap().values();
            // SAFETY: the output uses the same checked element layout as the input.
            let src =
                unsafe { words.transmute::<T>(len) }.ok_or_else(|| invalid("short output slot"))?;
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
        batches: &[GraphBatch<'_, T>],
        results: &mut [Vec<Vec<T>>],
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
                    .is_some_and(|s| s.graphs.contains(next.rows))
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
            self.device.replay(self.slots[active].graphs.get(b.rows)?)?;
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
}

impl<T: DeviceRepr> GraphPipeline<'_, T> {
    fn drain(&self) {
        let _ = self.upload.synchronize();
        let _ = self.device.stream.synchronize();
        let _ = self.download.synchronize();
    }
}

impl<T: DeviceRepr> Drop for GraphPipeline<'_, T> {
    fn drop(&mut self) {
        self.drain();
    }
}
