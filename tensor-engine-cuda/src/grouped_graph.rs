//! Capture a fixed grouped pipeline on its device stream.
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
    workspace: &'a mut GroupedWorkspace,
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
        let recorded = self.enqueue_grouped_q81_chain_sum_borrowed(x, &bound, workspace);
        // Recording queues no live work. Always end capture on submission errors.
        self.recording = None;
        self.check_status = false;
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = graph
            .map_err(|e| driver_error("instantiate grouped graph", &e))?
            .ok_or_else(|| error(ErrorCode::Internal, "empty grouped graph"))?;
        Ok(GroupedGraph {
            graph: Rc::new(graph),
            device: self,
            x,
            ids,
            workspace,
            _banks: PhantomData,
        })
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
        Ok(self.workspace.output.as_ref().expect("captured output"))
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
    workspace: GroupedWorkspace,
}

impl Entry {
    fn matches(&self, elements: usize, lengths: impl Iterator<Item = usize>) -> bool {
        self.x.values().len() == elements && self.ids.iter().map(|id| id.values().len()).eq(lengths)
    }

    fn borrow<'a>(&'a mut self, device: &'a mut Device) -> GroupedGraph<'a> {
        GroupedGraph {
            graph: self.graph.clone(),
            device,
            x: &mut self.x,
            ids: &mut self.ids,
            workspace: &mut self.workspace,
            _banks: PhantomData,
        }
    }
}

/// A bounded LRU of summed graphs for one device and fixed bank/slot sequence.
/// Entries own independent inputs, ID slots, scratch and output. Drop the
/// cache to release all entries and regain access to the device.
pub struct GroupedGraphCache<'a> {
    entries: VecDeque<Entry>,
    device: &'a mut Device,
    stages: Vec<(&'a Q81Bank, usize)>,
    capacity: usize,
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
            device,
            stages: stages.to_vec(),
            capacity,
        })
    }

    /// Upload the current values. Returns true when the shape was already
    /// captured. On a miss the oldest entry is evicted before allocating
    /// replacement storage, even if capture subsequently fails.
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
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        let mut x = Runtime::upload(self.device, BufferView::from_slice(x))?;
        let mut ids = ids
            .iter()
            .map(|&v| Runtime::upload(self.device, BufferView::from_slice(v)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut workspace = GroupedWorkspace::default();
        let graph = self
            .device
            .capture_grouped_q81_chain_sum(&mut x, &mut ids, &self.stages, &mut workspace)?
            .graph;
        self.entries.push_back(Entry {
            graph,
            x,
            ids,
            workspace,
        });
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
        self.entries
            .iter()
            .map(|e| {
                e.x.byte_len()
                    + e.ids.iter().map(GraphBuffer::byte_len).sum::<usize>()
                    + e.workspace.bytes()
            })
            .sum()
    }
}
