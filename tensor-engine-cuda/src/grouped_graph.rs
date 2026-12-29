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
            output: workspace.output.as_ref().expect("captured output"),
            _banks: PhantomData,
        })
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
        self.device
            .stream
            .memcpy_dtod(input.values(), self.x.values_mut())
            .map_err(|e| driver_error("copy grouped input", &e))
    }

    /// Queue a replay. Call [Self::finish] before accepting the result.
    pub fn launch(&mut self) -> Result<&GraphBuffer, TensorError> {
        let stream = &self.device.stream;
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_error("bind grouped graph", &e))?;
        // SAFETY: the captured executable and launch stream share a primary
        // context. The graph holds all buffers and the device exclusively
        // through submission. All later uses and frees follow on this stream.
        unsafe {
            cudarc::driver::result::graph::launch(self.graph.cu_graph_exec(), stream.cu_stream())
        }
        .map_err(|e| driver_error("launch grouped graph", &e))?;
        self.device.check_status = true;
        Ok(self.output)
    }

    /// Wait for pending launches and check their sticky ID error flag.
    pub fn finish(&mut self) -> Result<(), TensorError> {
        self.device.finish()
    }
}

// The graph must stay paired with the allocations used during capture.
// Moving this struct never moves the underlying device addresses.
struct Entry {
    graph: Rc<CudaGraph>,
    x: GraphBuffer,
    ids: Vec<GraphBuffer>,
    output: GraphBuffer,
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
            _banks: PhantomData,
        }
    }
}

/// A bounded LRU of summed graphs for one device and fixed bank/slot sequence.
/// Entries own independent inputs, ID slots and outputs. All launches are
/// serialized on the device stream and share scratch until the cache drops.
pub struct GroupedGraphCache<'a> {
    entries: VecDeque<Entry>,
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
    /// capacity. Otherwise grow on demand. Under byte pressure evict the
    /// smallest entry covering the deficit, breaking ties by recency.
    /// If none suffices, remove the largest first.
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
            let limit = available - combined.bytes();
            let mut retained = self.bytes() - self.scratch.bytes();
            while retained > limit {
                // Avoid cycling the full LRU when the working set is only
                // slightly too large. Prefer preserving large costly graphs.
                let deficit = retained - limit;
                let (i, bytes) = self
                    .entries
                    .iter()
                    .map(Entry::bytes)
                    .enumerate()
                    .min_by_key(|&(_, bytes)| (bytes < deficit, bytes.abs_diff(deficit)))
                    .expect("nonzero retained storage");
                self.entries.remove(i);
                retained -= bytes;
            }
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
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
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
        entries.push_back(Entry {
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
    /// not bytes. This promotes the entry and retains its last input values.
    pub fn get(&mut self, elements: usize, id_lengths: &[usize]) -> Option<GroupedGraph<'_>> {
        let i = self
            .entries
            .iter()
            .position(|e| e.matches(elements, id_lengths.iter().copied()))?;
        let entry = self.entries.remove(i)?;
        self.entries.push_back(entry);
        Some(self.entries.back_mut()?.borrow(self.device))
    }

    /// Device bytes retained by all entries, excluding shared banks, the
    /// device status word, pool reservations and driver graph metadata.
    pub fn bytes(&self) -> usize {
        self.scratch.bytes() + self.entries.iter().map(Entry::bytes).sum::<usize>()
    }
}
