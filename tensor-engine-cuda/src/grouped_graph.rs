//! Capture a fixed grouped pipeline on its device stream.
use super::*;
use cudarc::driver::{CudaGraph, sys};
use tensor_engine_runtime::Device as Runtime;

/// A fixed chain with stable device addresses. The graph borrows all storage
/// until dropped. Consumers must finish using an output before the next replay.
pub struct GroupedGraph<'a> {
    graph: CudaGraph,
    device: &'a mut Device,
    x: &'a mut GraphBuffer,
    ids: &'a mut [GraphBuffer],
    workspace: &'a mut GroupedWorkspace,
    _banks: Vec<&'a Q81Bank>,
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
            graph,
            device: self,
            x,
            ids,
            workspace,
            _banks: stages.iter().map(|s| s.0).collect(),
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
