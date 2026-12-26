//! Steps of a graph whose shapes stay the same from one call to the next.
//!
//! An input can be pinned: its device copy keeps its address, and the caller
//! refreshes its contents with `pin` before each step. Outputs stay on the
//! device, where a later step or a copy into a pinned input can read them. A
//! step can also be captured as a CUDA graph and replayed, which costs the host
//! one launch instead of one per kernel. A captured step must only use pinned
//! or cached inputs, because the capture copies nothing from the host.

use std::sync::Arc;

use cudarc::driver::{CudaGraph, CudaSlice, PushKernelArg};
use tensor_engine_core::{ErrorCode, TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_ir::ResolvedGraph;

use crate::dev::DevValue;
use crate::{CachedDevice, driver_error, error};

/// One run of a graph: its outputs, on the device, and the CUDA graph that
/// runs it again, if it was captured.
pub struct Step {
    outputs: Vec<DevValue>,
    fault: CudaSlice<u32>,
    graph: Option<CudaGraph>,
}

impl CachedDevice {
    /// Sets the input `key` to `batch`; the batch says whether it is a constant
    /// or per row. The device copy keeps its address while the shape stays the
    /// same, so a captured step can read it.
    pub fn pin(&mut self, key: [u8; 16], batch: &TensorBatch<'_>) -> Result<(), TensorError> {
        batch.check("operand")?;
        let bytes = crate::view::input_bytes(batch)?;
        let same = self.pinned.get(&key).is_some_and(|value| {
            value.desc == batch.descriptor && value.byte_len().ok() == Some(bytes.len())
        });
        if same {
            let value = self
                .pinned
                .get_mut(&key)
                .ok_or_else(|| error(ErrorCode::Internal, "a pinned value vanished"))?;
            let buf = Arc::get_mut(&mut value.buf)
                .ok_or_else(|| error(ErrorCode::Internal, "a pinned value is still in use"))?;
            self.device.write_bytes(buf, bytes)
        } else {
            let value = self.device.upload_batch(batch)?;
            self.pinned.insert(key, value);
            Ok(())
        }
    }

    /// Forgets the pinned constant `key`.
    pub fn unpin(&mut self, key: [u8; 16]) {
        self.pinned.remove(&key);
    }

    /// Runs `graph` now, and keeps its outputs on the device.
    pub fn eager_step(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
    ) -> Result<Step, TensorError> {
        tensor_engine_runtime::check_inputs(graph, inputs, 1)?;
        let (values, fault) = self.run_nodes(None, graph, inputs, cache_keys, 1)?;
        let outputs = outputs_of(graph, &values)?;
        Ok(Step {
            outputs,
            fault,
            graph: None,
        })
    }

    /// Records `graph` as a CUDA graph without running it. The caller runs the
    /// step eagerly first, so that the constants the step needs are on the device.
    pub fn capture_step(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
    ) -> Result<Step, TensorError> {
        tensor_engine_runtime::check_inputs(graph, inputs, 1)?;
        self.device.begin_capture()?;
        let run = self.run_nodes(None, graph, inputs, cache_keys, 1);
        let captured = self.device.end_capture();
        let (values, fault) = run?;
        let captured =
            captured?.ok_or_else(|| error(ErrorCode::Internal, "the step captured no work"))?;
        let outputs = outputs_of(graph, &values)?;
        Ok(Step {
            outputs,
            fault,
            graph: Some(captured),
        })
    }

    /// Runs a captured step again. Its inputs must have been refreshed.
    pub fn replay_step(&mut self, step: &Step) -> Result<(), TensorError> {
        match &step.graph {
            Some(graph) => graph
                .launch()
                .map_err(|e| driver_error("replay a graph", &e)),
            None => Ok(()),
        }
    }

    /// Checks the fault flag of a step. Waits for the step to finish.
    pub fn check_step(&mut self, step: &Step) -> Result<(), TensorError> {
        self.device.check_fault(&step.fault, "the graph")
    }

    /// Copies output `index` of `step` to the host.
    pub fn step_download(
        &mut self,
        step: &Step,
        index: usize,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<(), TensorError> {
        let value = step
            .outputs
            .get(index)
            .ok_or_else(|| error(ErrorCode::Internal, "the step has no such output"))?;
        self.device.download_to(value, output)
    }

    /// Copies the first `count` rows of each head of output `index` of `step`
    /// into the pinned constant `dst`, from row `offset` on. Both are
    /// [heads, rows, head].
    pub fn copy_step_rows(
        &mut self,
        step: &Step,
        index: usize,
        dst: [u8; 16],
        offset: usize,
        count: usize,
    ) -> Result<(), TensorError> {
        let src = step
            .outputs
            .get(index)
            .ok_or_else(|| error(ErrorCode::Internal, "the step has no such output"))?;
        let target = self
            .pinned
            .get(&dst)
            .ok_or_else(|| error(ErrorCode::Internal, "the target is not pinned"))?;
        self.device.copy_rows(src, target, offset, count)
    }

    /// Copies the first `count` rows of each head of the pinned constant `src`
    /// into the pinned constant `dst`, from row `offset` on.
    pub fn copy_pinned_rows(
        &mut self,
        src: [u8; 16],
        dst: [u8; 16],
        offset: usize,
        count: usize,
    ) -> Result<(), TensorError> {
        let source = self
            .pinned
            .get(&src)
            .ok_or_else(|| error(ErrorCode::Internal, "the source is not pinned"))?;
        let target = self
            .pinned
            .get(&dst)
            .ok_or_else(|| error(ErrorCode::Internal, "the target is not pinned"))?;
        self.device.copy_rows(source, target, offset, count)
    }
}

fn outputs_of(
    graph: &ResolvedGraph<'_>,
    values: &[Option<DevValue>],
) -> Result<Vec<DevValue>, TensorError> {
    graph
        .graph()
        .outputs()
        .iter()
        .map(|id| {
            values
                .get(id.index())
                .and_then(|value| value.clone())
                .ok_or_else(|| error(ErrorCode::Internal, "an output was not computed"))
        })
        .collect()
}

impl crate::Device {
    /// Overwrites a whole device buffer with `bytes` from the host.
    pub(crate) fn write_bytes(
        &self,
        buf: &mut CudaSlice<u8>,
        bytes: &[u8],
    ) -> Result<(), TensorError> {
        self.stream
            .memcpy_htod(bytes, buf)
            .map_err(|e| driver_error("copy to the device", &e))
    }

    /// Starts recording the work of the stream as a CUDA graph.
    pub(crate) fn begin_capture(&self) -> Result<(), TensorError> {
        self.capturing.set(true);
        self.stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .map_err(|e| {
                self.capturing.set(false);
                driver_error("start a capture", &e)
            })
    }

    /// Ends the recording, and returns the graph if any work was recorded.
    pub(crate) fn end_capture(&self) -> Result<Option<CudaGraph>, TensorError> {
        let graph = self
            .stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
        self.capturing.set(false);
        graph.map_err(|e| driver_error("end a capture", &e))
    }

    /// Copies the rows of `src` into `dst` as `copy_rows_f32` does. Both are
    /// [heads, rows, head] of the same type.
    pub(crate) fn copy_rows(
        &self,
        src: &DevValue,
        dst: &DevValue,
        offset: usize,
        count: usize,
    ) -> Result<(), TensorError> {
        let [heads, src_rows, head] = src.desc.shape[..] else {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "copy_rows takes [heads, rows, head]",
            ));
        };
        let [dst_heads, dst_rows, dst_head] = dst.desc.shape[..] else {
            return Err(error(
                ErrorCode::ShapeMismatch,
                "copy_rows takes [heads, rows, head]",
            ));
        };
        if heads != dst_heads || head != dst_head || offset + count > dst_rows || count > src_rows {
            return Err(error(ErrorCode::ShapeMismatch, "copy_rows does not fit"));
        }
        let total = heads * count * head;
        if total == 0 {
            return Ok(());
        }
        let as_u64 = |x: usize| x as u64;
        let (heads, src_rows, dst_rows, offset, head, count) = (
            as_u64(heads),
            as_u64(src_rows),
            as_u64(dst_rows),
            as_u64(offset),
            as_u64(head),
            as_u64(count),
        );
        let mut builder = self.stream.launch_builder(&self.copy_rows_f32);
        builder
            .arg(&*src.buf)
            .arg(&*dst.buf)
            .arg(&heads)
            .arg(&src_rows)
            .arg(&dst_rows)
            .arg(&offset)
            .arg(&head)
            .arg(&count);
        let config = crate::unary::launch_config(total)?;
        // SAFETY: the arguments match the parameters of `copy_rows_f32`, and the
        // grid covers every element copied, which the kernel checks again.
        unsafe { builder.launch(config) }.map_err(|e| driver_error("launch the kernel", &e))?;
        Ok(())
    }
}
