//! Capture a fixed grouped pipeline on its device stream.
use super::grouped::ScratchSize;
use super::*;
use cudarc::driver::{CudaGraph, sys};
use std::{collections::VecDeque, marker::PhantomData, rc::Rc};
use tensor_engine_core::BufferView;
use tensor_engine_runtime::Device as Runtime;

/// A fixed chain with stable device addresses. The graph borrows all storage
/// until dropped. Consumers must finish using an output before the next replay.
pub struct GroupedGraph<'a> {
    graph: Rc<CudaGraph>,
    device: &'a mut Device,
    x: &'a mut GraphBuffer,
    ids: &'a mut [GraphBuffer],
    output: &'a GraphBuffer,
    warmup_ready: bool,
    _banks: PhantomData<&'a Q81Bank>,
}

impl Device {
    pub(crate) fn grouped_stream(&self) -> &Arc<CudaStream> {
        self.recording.as_ref().unwrap_or(&self.stream)
    }

    /// Warm up and capture a summed chain. Each stage names a bank and the
    /// index of its ID buffer. Repeated indices share routing work.
    /// Replay runs on the original device stream, including the default stream.
    /// Setup runs the chain once and checks pending errors before capture.
    pub fn capture_grouped_q81_chain_sum<'a>(
        &'a mut self,
        x: &'a mut GraphBuffer,
        ids: &'a mut [GraphBuffer],
        stages: &[(&'a Q81Bank, usize)],
        workspace: &'a mut GroupedWorkspace,
    ) -> Result<GroupedGraph<'a>, TensorError> {
        if self.stream.context().is_managing_stream_synchronization()
            || ids
                .iter()
                .any(|id| !id.is_on(self) || !id.byte_len().is_multiple_of(4))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "expected grouped buffers on a capture stream",
            ));
        }
        let bound = stages
            .iter()
            .map(|&(bank, i)| {
                ids.get(i)
                    .map(|id| (bank, id))
                    .ok_or_else(|| error(ErrorCode::IndexOutOfRange, "missing grouped ID buffer"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Materialize all allocations outside capture. The identical second
        // enqueue only writes into this workspace's existing buffers.
        self.enqueue_grouped_q81_chain_sum_borrowed(x, &bound, workspace)?;
        self.finish()?;
        let graph = self.record_grouped(x, &bound, workspace)?;
        Ok(GroupedGraph {
            graph: Rc::new(graph),
            device: self,
            x,
            ids,
            warmup_ready: true,
            output: workspace.output.as_ref().expect("captured output"),
            _banks: PhantomData,
        })
    }

    fn launch_grouped(&mut self, graph: &CudaGraph) -> Result<(), TensorError> {
        let stream = &self.stream;
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_error("bind grouped graph", &e))?;
        // SAFETY: the captured executable and launch stream share a primary
        // context. The caller holds all buffers and the device exclusively
        // through submission. All later uses and frees follow on this stream.
        unsafe { cudarc::driver::result::graph::launch(graph.cu_graph_exec(), stream.cu_stream()) }
            .map_err(|e| driver_error("launch grouped graph", &e))?;
        self.check_status = true;
        Ok(())
    }

    // Only record after a successful warmup or when rebinding a previously
    // captured shape into scratch at least as large in every dimension.
    fn record_grouped(
        &mut self,
        x: &GraphBuffer,
        bound: &[(&Q81Bank, &GraphBuffer)],
        workspace: &mut GroupedWorkspace,
    ) -> Result<CudaGraph, TensorError> {
        // Capture on an isolated stream so legacy default streams also work.
        // No work executes there. All launches, reads and frees stay ordered
        // on the original stream, without capturing cudarc's cross-stream waits.
        let context = CudaContext::new(self.stream.context().ordinal())
            .map_err(|e| driver_error("open capture context", &e))?;
        if context.cu_ctx() != self.stream.context().cu_ctx() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped capture context mismatch",
            ));
        }
        // SAFETY: this private wrapper only records work, never runs it.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|e| driver_error("create capture stream", &e))?;
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(|e| driver_error("begin grouped capture", &e))?;
        self.recording = Some(stream.clone());
        let recorded = self.enqueue_grouped_q81_chain_sum_borrowed(x, bound, workspace);
        // Recording queues no live work. Always end capture on submission errors.
        self.recording = None;
        self.check_status = false;
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = graph
            .map_err(|e| driver_error("instantiate grouped graph", &e))?
            .ok_or_else(|| error(ErrorCode::Internal, "empty grouped graph"))?;
        Ok(graph)
    }
}

impl GroupedGraph<'_> {
    /// Replace the contiguous F32 input without changing its address.
    pub fn set_input(&mut self, values: &[f32]) -> Result<(), TensorError> {
        if values.len() != self.x.values().len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped input length mismatch",
            ));
        }
        self.warmup_ready = false;
        self.device
            .stream
            .memcpy_htod(values, self.x.values_mut())
            .map_err(|e| driver_error("update grouped input", &e))
    }

    /// Replace IDs in one slot. Each launch validates their range on device.
    pub fn set_ids(&mut self, slot: usize, values: &[u32]) -> Result<(), TensorError> {
        let ids = self
            .ids
            .get_mut(slot)
            .ok_or_else(|| error(ErrorCode::IndexOutOfRange, "missing grouped ID buffer"))?;
        if std::mem::size_of_val(values) != ids.byte_len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped ID length mismatch",
            ));
        }
        // SAFETY: checked equal byte counts, and u32 and f32 have identical alignment.
        let mut words = unsafe { ids.values_mut().transmute_mut::<u32>(values.len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid grouped ID buffer"))?;
        self.warmup_ready = false;
        self.device
            .stream
            .memcpy_htod(values, &mut words)
            .map_err(|e| driver_error("update grouped IDs", &e))
    }

    /// Replace the input from another contiguous F32 buffer on this stream.
    pub fn set_device_input(&mut self, input: &GraphBuffer) -> Result<(), TensorError> {
        if !input.is_on(self.device) || input.byte_len() != self.x.byte_len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "grouped device input mismatch",
            ));
        }
        self.warmup_ready = false;
        self.device
            .stream
            .memcpy_dtod(input.values(), self.x.values_mut())
            .map_err(|e| driver_error("copy grouped input", &e))
    }

    /// Consume the checked warmup output once, or replay if it is unavailable.
    /// Only the first cache borrow after a miss can reuse that output. Input
    /// or ID updates and explicit launches invalidate it. Call [Self::finish]
    /// before accepting the result, as with [Self::launch].
    pub fn launch_or_reuse(&mut self) -> Result<&GraphBuffer, TensorError> {
        if std::mem::take(&mut self.warmup_ready) {
            Ok(self.output)
        } else {
            self.launch()
        }
    }

    /// Queue a replay. Call [Self::finish] before accepting the result.
    pub fn launch(&mut self) -> Result<&GraphBuffer, TensorError> {
        self.warmup_ready = false;
        self.device.launch_grouped(&self.graph)?;
        Ok(self.output)
    }

    /// Wait for pending launches and check their sticky ID error flag.
    pub fn finish(&mut self) -> Result<(), TensorError> {
        self.device.finish()
    }
}

// Keep only shape metadata after eviction. A bounded window lets a
// previously hot shape lose priority when the workload changes.
const WINDOW: usize = 32;
type Shape = (usize, Vec<usize>);

#[derive(Default)]
struct History(VecDeque<Rc<Shape>>);

impl History {
    fn record(&mut self, shape: &Rc<Shape>) {
        if self.0.len() == WINDOW {
            self.0.pop_front();
        }
        self.0.push_back(shape.clone());
    }

    fn score(&self, shape: &Shape, warmup_macs: u128) -> u128 {
        let uses = self.0.iter().filter(|s| s.as_ref() == shape).count();
        // One prior use gives newly prepared shapes a nonzero score.
        warmup_macs.saturating_mul(1 + uses as u128)
    }
}

// The graph must stay paired with the allocations used during capture.
// Moving this struct never moves the underlying device addresses.
struct Entry {
    graph: Rc<CudaGraph>,
    x: GraphBuffer,
    ids: Vec<GraphBuffer>,
    output: GraphBuffer,
    warmup_ready: bool,
    shape: Rc<Shape>,
    warmup_macs: u128,
}

impl Entry {
    fn bytes(&self) -> usize {
        self.x.byte_len()
            + self.ids.iter().map(GraphBuffer::byte_len).sum::<usize>()
            + self.output.byte_len()
    }

    fn matches(&self, elements: usize, lengths: impl Iterator<Item = usize>) -> bool {
        self.x.values().len() == elements && self.ids.iter().map(|id| id.values().len()).eq(lengths)
    }

    fn borrow<'a>(&'a mut self, device: &'a mut Device) -> GroupedGraph<'a> {
        GroupedGraph {
            graph: self.graph.clone(),
            device,
            x: &mut self.x,
            ids: &mut self.ids,
            output: &self.output,
            warmup_ready: std::mem::take(&mut self.warmup_ready),
            _banks: PhantomData,
        }
    }
}

/// A bounded cache of summed graphs for one device and fixed bank/slot sequence.
/// Entries own independent inputs, ID slots and outputs. All launches are
/// serialized on the device stream and share scratch until the cache drops.
pub struct GroupedGraphCache<'a> {
    entries: VecDeque<Entry>,
    history: History,
    scratch: GroupedWorkspace,
    device: &'a mut Device,
    stages: Vec<(&'a Q81Bank, usize)>,
    capacity: usize,
    budget: Option<usize>,
}

impl<'a> GroupedGraphCache<'a> {
    /// Limit the number of resident shapes. Capacity and stage count must be positive.
    pub fn new(
        device: &'a mut Device,
        stages: &[(&'a Q81Bank, usize)],
        capacity: usize,
    ) -> Result<Self, TensorError> {
        if capacity == 0 || stages.is_empty() {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "expected nonempty grouped cache and stages",
            ));
        }
        Ok(Self {
            entries: VecDeque::new(),
            history: History::default(),
            scratch: GroupedWorkspace::default(),
            device,
            stages: stages.to_vec(),
            capacity,
            budget: None,
        })
    }

    /// Reserve shared scratch before capturing any graphs. Each shape is
    /// (F32 input element count, ordered UInt32 slot lengths), as in [Self::get].
    /// Supply the largest requirements or all expected shapes. No inputs,
    /// outputs or graph entries are created until [Self::prepare]. Shapes
    /// beyond the reservation still grow scratch and rebind existing graphs.
    pub fn with_shapes(
        device: &'a mut Device,
        stages: &[(&'a Q81Bank, usize)],
        capacity: usize,
        shapes: &[(usize, &[usize])],
    ) -> Result<Self, TensorError> {
        let mut cache = Self::new(device, stages, capacity)?;
        let mut size = ScratchSize::default();
        for &(elements, lengths) in shapes {
            size.include(cache.device.grouped_size(stages, elements, lengths)?.0);
        }
        cache.scratch = cache.device.grouped_scratch(size)?;
        Ok(cache)
    }

    /// Limit live device storage counted by [Self::bytes]. Reserve scratch
    /// when it fits alongside the largest distinct planned entries up to
    /// capacity. Otherwise grow on demand. Retain entries by estimated
    /// warmup MACs times one plus recent successful lookups. Prefer newer
    /// entries on ties and skip candidates that no longer fit.
    /// Weights, the device status word and CUDA allocator overhead are separate.
    pub fn with_budget(
        device: &'a mut Device,
        stages: &[(&'a Q81Bank, usize)],
        capacity: usize,
        shapes: &[(usize, &[usize])],
        budget: usize,
    ) -> Result<Self, TensorError> {
        let mut cache = Self::new(device, stages, capacity)?;
        cache.budget = Some(budget);
        let mut size = ScratchSize::default();
        let mut distinct = std::collections::HashSet::new();
        let mut entries = Vec::new();
        for &(elements, lengths) in shapes {
            if distinct.insert((elements, lengths)) {
                let (scratch, bytes) = cache.device.grouped_size(stages, elements, lengths)?;
                size.include(scratch);
                entries.push(bytes);
            }
        }
        entries.sort_unstable_by(|a, b| b.cmp(a));
        let required = entries
            .into_iter()
            .take(capacity)
            .try_fold(size.bytes(), usize::checked_add);
        if required.is_some_and(|n| n <= budget) {
            cache.scratch = cache.device.grouped_scratch(size)?;
        }
        Ok(cache)
    }

    // The incoming entry always gets a slot. Greedily retain the highest
    // expected rebuild work that fits, preserving recency order for ties.
    // This runs only on a miss that needs space, never on a replay.
    fn retain_entries(&mut self, mut available: usize) {
        if self.entries.len() < self.capacity && self.bytes() - self.scratch.bytes() <= available {
            return;
        }
        let mut ranked: Vec<_> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                (
                    self.history.score(&entry.shape, entry.warmup_macs),
                    i,
                    entry.bytes(),
                )
            })
            .collect();
        ranked.sort_unstable();
        let mut keep = vec![false; ranked.len()];
        let mut slots = self.capacity - 1;
        for (_, i, bytes) in ranked.into_iter().rev() {
            if slots == 0 {
                break;
            }
            if bytes <= available {
                available -= bytes;
                slots -= 1;
                keep[i] = true;
            }
        }
        let mut keep = keep.into_iter();
        self.entries.retain(|_| keep.next().unwrap());
    }

    // Reject an oversized shape before any eviction.
    fn make_room(
        &mut self,
        elements: usize,
        ids: &[&[u32]],
        budget: usize,
    ) -> Result<(), TensorError> {
        let lengths: Vec<_> = ids.iter().map(|id| id.len()).collect();
        let (size, bytes) = self.device.grouped_size(&self.stages, elements, &lengths)?;
        let Some(available) = budget.checked_sub(bytes).filter(|&n| n >= size.bytes()) else {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "grouped shape exceeds cache budget",
            ));
        };
        let mut combined = self.scratch.scratch_size();
        combined.include(size);
        // Prior high-water marks may leave too little room even after all
        // entries are evicted. Drop their graphs before dropping scratch.
        if combined.bytes() > available {
            self.entries.clear();
            self.scratch = GroupedWorkspace::default();
        } else {
            self.retain_entries(available - combined.bytes());
        }
        Ok(())
    }

    /// Upload the current values. Returns true when the shape was already
    /// captured. On a miss entries are evicted as needed before allocating
    /// replacement storage. Growing shared scratch re-records existing
    /// graphs. A recording failure invalidates the cache. Prepare the
    /// largest shape first when known to avoid intermediate growth.
    pub fn prepare(&mut self, x: &[f32], ids: &[&[u32]]) -> Result<bool, TensorError> {
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.matches(x.len(), ids.iter().map(|v| v.len())))
        {
            let mut entry = self.entries.remove(i).unwrap();
            // Discard a partially updated entry if an upload fails.
            let mut graph = entry.borrow(self.device);
            graph.set_input(x)?;
            for (slot, values) in ids.iter().enumerate() {
                graph.set_ids(slot, values)?;
            }
            drop(graph);
            self.entries.push_back(entry);
            return Ok(true);
        }
        if self.stages.iter().any(|&(_, i)| i >= ids.len()) {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "missing grouped ID buffer",
            ));
        }
        if let Some(budget) = self.budget {
            self.make_room(x.len(), ids, budget)?;
        } else if self.entries.len() == self.capacity {
            self.retain_entries(usize::MAX);
        }
        let mut x = Runtime::upload(self.device, BufferView::from_slice(x))?;
        let mut ids = ids
            .iter()
            .map(|&v| Runtime::upload(self.device, BufferView::from_slice(v)))
            .collect::<Result<Vec<_>, _>>()?;
        // Don't leave any executable reachable if growing scratch or
        // recording fails. A failed enqueue may have dropped a buffer even
        // when the requested shape was smaller than the previous one.
        let mut entries = std::mem::take(&mut self.entries);
        let mut scratch = std::mem::take(&mut self.scratch);
        let before = scratch.bytes();
        let graph = self
            .device
            .capture_grouped_q81_chain_sum(&mut x, &mut ids, &self.stages, &mut scratch)?
            .graph;
        let output = scratch.output.take().expect("captured output");
        // Each scratch buffer only grows. Growth changes device addresses
        // embedded in CUDA Graphs. Re-record without executing old inputs
        // or touching their deferred ID status. Hits never take this path.
        if scratch.bytes() > before {
            for _ in 0..entries.len() {
                let mut entry = entries.pop_front().unwrap();
                let bound: Vec<_> = self
                    .stages
                    .iter()
                    .map(|&(bank, slot)| (bank, &entry.ids[slot]))
                    .collect();
                scratch.output = Some(entry.output);
                let updated = self.device.record_grouped(&entry.x, &bound, &mut scratch)?;
                entry.output = scratch.output.take().expect("captured output");
                entry.graph = Rc::new(updated);
                entries.push_back(entry);
            }
        }
        let shape = Rc::new((
            x.values().len(),
            ids.iter().map(|id| id.values().len()).collect::<Vec<_>>(),
        ));
        let warmup_macs = self
            .stages
            .iter()
            .map(|(bank, slot)| bank.warmup_macs(shape.1[*slot]))
            .sum();
        entries.push_back(Entry {
            warmup_ready: true,
            shape,
            warmup_macs,
            graph,
            x,
            ids,
            output,
        });
        self.scratch = scratch;
        self.entries = entries;
        Ok(false)
    }

    /// Borrow a resident shape without transfers. Lengths count elements,
    /// not bytes. Each successful lookup counts once in the last 32 uses,
    /// even after eviction. Uploads and failed lookups do not add uses.
    pub fn get(&mut self, elements: usize, id_lengths: &[usize]) -> Option<GroupedGraph<'_>> {
        let i = self
            .entries
            .iter()
            .position(|e| e.matches(elements, id_lengths.iter().copied()))?;
        let entry = self.entries.remove(i)?;
        self.history.record(&entry.shape);
        self.entries.push_back(entry);
        Some(self.entries.back_mut()?.borrow(self.device))
    }

    /// Device bytes retained by all entries, excluding shared banks, the
    /// device status word, pool reservations and driver graph metadata.
    pub fn bytes(&self) -> usize {
        self.scratch.bytes() + self.entries.iter().map(Entry::bytes).sum::<usize>()
    }
}

#[test]
fn grouped_frequency_expires_and_survives_recapture() {
    let hot = Rc::new((64, vec![1, 2]));
    let costly = Rc::new((64, vec![2, 2]));
    let mut history = History::default();
    assert!(history.score(&costly, 3) > history.score(&hot, 1));
    for _ in 0..4 {
        history.record(&hot);
    }
    let rebuilt = Rc::new((*hot).clone());
    assert!(history.score(&rebuilt, 1) > history.score(&costly, 3));
    for _ in 0..WINDOW {
        history.record(&costly);
    }
    assert_eq!(history.score(&rebuilt, 1), 1);
    assert_eq!(history.score(&costly, 3), 3 * (WINDOW as u128 + 1));
}

/// Planned graphs sharing one set of input, ID and sum allocations. Each
/// launch reads prefixes of the most recent upload. Use [GroupedGraphCache]
/// instead when each shape needs to retain its own independent values.
pub struct SharedGroupedGraphCache<'a> {
    plans: Vec<SharedPlan>,
    x: GraphBuffer,
    ids: Vec<GraphBuffer>,
    workspace: GroupedWorkspace,
    device: &'a mut Device,
    stages: Vec<(&'a Q81Bank, usize)>,
    uploaded: Option<Shape>,
    valid: bool,
}

struct SharedPlan {
    shape: Shape,
    sums: usize,
    graph: Option<Rc<CudaGraph>>,
}

impl<'a> SharedGroupedGraphCache<'a> {
    /// Reserve the per-buffer maxima before capturing any graph. Reject
    /// insufficient budgets up front. All shapes must use the same slots.
    pub fn new(
        device: &'a mut Device,
        stages: &[(&'a Q81Bank, usize)],
        shapes: &[(usize, &[usize])],
        budget: usize,
    ) -> Result<Self, TensorError> {
        if stages.is_empty() || shapes.is_empty() {
            return Err(error(ErrorCode::ShapeMismatch, "empty shared grouped plan"));
        }
        let mut plans = Vec::new();
        let mut size = ScratchSize::default();
        let mut input = 0;
        let mut slots = vec![0; shapes[0].1.len()];
        let mut output = 0;
        for &(elements, lengths) in shapes {
            if lengths.len() != slots.len() || lengths.contains(&0) {
                return Err(error(ErrorCode::ShapeMismatch, "invalid shared ID slots"));
            }
            let (scratch, bytes) = device.grouped_size(stages, elements, lengths)?;
            let sums = bytes / 4 - elements - lengths.iter().sum::<usize>();
            size.include(scratch);
            input = input.max(elements);
            output = output.max(sums);
            for (slot, &len) in slots.iter_mut().zip(lengths) {
                *slot = len.max(*slot);
            }
            let shape = (elements, lengths.to_vec());
            if !plans.iter().any(|p: &SharedPlan| p.shape == shape) {
                plans.push(SharedPlan {
                    shape,
                    sums,
                    graph: None,
                });
            }
        }
        let required = slots
            .iter()
            .try_fold(input + output, |n, &len| n.checked_add(len))
            .and_then(|n| n.checked_mul(4))
            .and_then(|b| b.checked_add(size.bytes()))
            .ok_or_else(overflow)?;
        if required > budget {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "shared grouped plan exceeds budget",
            ));
        }
        let mut workspace = device.grouped_scratch(size)?;
        workspace.output = Some(GraphBuffer::uninit(&device.stream, output * 4)?);
        let x = GraphBuffer::uninit(&device.stream, input * 4)?;
        let ids = slots
            .into_iter()
            .map(|n| GraphBuffer::uninit(&device.stream, n * 4))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            plans,
            x,
            ids,
            workspace,
            device,
            stages: stages.to_vec(),
            uploaded: None,
            valid: true,
        })
    }

    /// Replace the active data without changing graph addresses. Shorter
    /// uploads make the previous tail inaccessible until uploaded again.
    pub fn upload(&mut self, x: &[f32], ids: &[&[u32]]) -> Result<(), TensorError> {
        if x.len() > self.x.values().len()
            || ids.len() != self.ids.len()
            || ids
                .iter()
                .zip(&self.ids)
                .any(|(v, b)| v.is_empty() || v.len() > b.values().len())
            || x.is_empty()
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid shared grouped upload",
            ));
        }
        self.uploaded = None;
        self.device
            .stream
            .memcpy_htod(x, &mut self.x.values_mut().slice_mut(..x.len()))
            .map_err(|e| driver_error("upload shared input", &e))?;
        for (buffer, values) in self.ids.iter_mut().zip(ids) {
            // SAFETY: each checked prefix contains one aligned word per ID.
            let mut words =
                unsafe { buffer.values_mut().transmute_mut::<u32>(values.len()) }.unwrap();
            self.device
                .stream
                .memcpy_htod(*values, &mut words)
                .map_err(|e| driver_error("upload shared IDs", &e))?;
        }
        self.uploaded = Some((x.len(), ids.iter().map(|v| v.len()).collect()));
        Ok(())
    }

    /// Return a graph hit flag and the exact active output. A miss consumes
    /// the warmup result. Finish before accepting results. Recreate the
    /// cache after capture failure, which can release shared allocations.
    pub fn run(
        &mut self,
        elements: usize,
        lengths: &[usize],
    ) -> Result<(bool, cudarc::driver::CudaView<'_, f32>), TensorError> {
        if !self.valid {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalidated shared grouped cache",
            ));
        }
        let plan = self
            .plans
            .iter_mut()
            .find(|p| p.shape.0 == elements && p.shape.1 == lengths)
            .ok_or_else(|| error(ErrorCode::ShapeMismatch, "unplanned shared grouped shape"))?;
        if !self
            .uploaded
            .as_ref()
            .is_some_and(|(n, ids)| elements <= *n && lengths.iter().zip(ids).all(|(a, b)| a <= b))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "upload does not cover grouped shape",
            ));
        }
        let hit = plan.graph.is_some();
        if let Some(graph) = &plan.graph {
            self.device.launch_grouped(graph)?;
        } else {
            self.x.set_active_words(elements);
            for (id, &n) in self.ids.iter_mut().zip(lengths) {
                id.set_active_words(n);
            }
            self.workspace
                .output
                .as_mut()
                .unwrap()
                .set_active_words(plan.sums);
            self.valid = false;
            plan.graph = Some(
                self.device
                    .capture_grouped_q81_chain_sum(
                        &mut self.x,
                        &mut self.ids,
                        &self.stages,
                        &mut self.workspace,
                    )?
                    .graph,
            );
            self.valid = true;
        }
        Ok((
            hit,
            self.workspace
                .output
                .as_ref()
                .unwrap()
                .values()
                .slice(..plan.sums),
        ))
    }

    /// Synchronize and check deferred routing errors.
    pub fn finish(&mut self) -> Result<(), TensorError> {
        self.device.finish()
    }

    /// Live device allocations, excluding weights, status and driver metadata.
    pub fn bytes(&self) -> usize {
        let output = self
            .workspace
            .output
            .as_ref()
            .map_or(0, |v| v.values().len());
        self.workspace.scratch_size().bytes()
            + 4 * (output
                + self.x.values().len()
                + self.ids.iter().map(|v| v.values().len()).sum::<usize>())
    }
}

mod pipeline;
pub use pipeline::{GroupedBatch, GroupedPipeline};
