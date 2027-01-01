use super::{Device, GraphBuffer, Queue, SharedBuffer, error, product::Product};
use objc2_metal::{MTLBuffer, MTLResource};
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_runtime::{
    DeviceOp,
    dense::{Kernel, binary_upload_code},
    strided::Call,
};

impl tensor_engine_runtime::Device for Device {
    type Buffer = GraphBuffer;

    fn enqueue_update(
        &mut self,
        target: &mut std::sync::Arc<GraphBuffer>,
        patch: &GraphBuffer,
        update: tensor_engine_runtime::SliceUpdate,
        available: usize,
    ) -> Result<Option<GraphBuffer>, TensorError> {
        if !target.pool.same_queue(&self.pool)
            || !patch.pool.same_queue(&self.pool)
            || target.len != update.target_bytes()
            || patch.len != update.patch_bytes()
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal slice update",
            ));
        }
        if patch.len == 0 {
            return Ok(None);
        }
        let unique = target.owner.is_none() && std::sync::Arc::get_mut(target).is_some();
        let params = update.dispatch(unique, available)?;
        let replacement = if unique {
            None
        } else {
            Some(self.graph_buffer(target.len)?)
        };
        let (old, out) = match &replacement {
            Some(new) => (&target.buffer, &new.buffer),
            None => (&patch.buffer, &target.buffer),
        };
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.resident_update,
                &[old, &patch.buffer, out],
                &params,
                [params[0] as usize, 1, 1],
            );
            Ok(())
        })?;
        Ok(replacement)
    }

    fn shares_resident_slice(&self, source: &GraphBuffer, range: std::ops::Range<usize>) -> bool {
        !range.is_empty() && (source.buffer.offset + range.start).is_multiple_of(4)
    }

    fn resident_slice(
        &mut self,
        source: &std::sync::Arc<GraphBuffer>,
        range: std::ops::Range<usize>,
    ) -> Result<Option<tensor_engine_runtime::ResidentSlice<GraphBuffer>>, TensorError> {
        use tensor_engine_runtime::ResidentSlice;
        if !source.is_on(self) || range.start > range.end || range.end > source.len {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal resident slice",
            ));
        }
        let len = range.len();
        let offset = source.buffer.offset + range.start;
        if !offset.is_multiple_of(4) || len == 0 {
            // Device arguments need aligned binding offsets. Keep narrow
            // byte slices on the GPU even when they cannot be bound directly.
            let out = self.graph_buffer(len)?;
            if len != 0 {
                self.queued(|device, queue| {
                    device.step(
                        &*queue.encoder()?,
                        &device.copy_slice,
                        &[&source.buffer, &out.buffer],
                        &(range.start as u64),
                        [len, 1, 1],
                    );
                    Ok(())
                })?;
            }
            return Ok(Some(ResidentSlice::Copy(out)));
        }
        Ok(Some(ResidentSlice::View(GraphBuffer {
            buffer: SharedBuffer {
                raw: source.buffer.raw.clone(),
                offset,
            },
            len,
            pool: source.pool.clone(),
            identity: Default::default(),
            owner: Some(source.owner.as_ref().unwrap_or(source).clone()),
        })))
    }

    fn supports_resident_queue(&self) -> bool {
        true
    }

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        if super::double::scalar(op).is_some()
            || super::double::select(op).is_some()
            || Kernel::select(op).is_some()
            || Product::select(op).is_some()
        {
            return Some(0);
        }
        let call = Call::select(op).filter(|call| self.operators.support(call))?;
        Some(call.workspace())
    }

    fn supports_integer_panels(&self) -> bool {
        true
    }
    fn integer_panel(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: [&GraphBuffer; 2],
        previous: Option<GraphBuffer>,
    ) -> Result<GraphBuffer, TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid integer panel");
        if inputs
            .iter()
            .copied()
            .chain(previous.as_ref())
            .any(|b| b.buffer.device() != self.device)
        {
            return Err(invalid());
        }
        let (call, bytes) = tensor_engine_runtime::strided::Wide::panel(
            op,
            inputs.map(|b| b.len),
            previous.as_ref().map(|b| b.len),
        )
        .ok_or_else(invalid)?;
        let out = match previous {
            Some(b) if b.owner.is_some() => return Err(invalid()),
            Some(b) => b,
            None => self.graph_buffer(bytes)?,
        };
        self.queued(|device, queue| {
            device.operator(
                &queue.encoder()?,
                op,
                &call,
                &inputs.map(|b| &b.buffer),
                &out,
            )
        })?;
        self.wait()?;
        Ok(out)
    }

    fn selected_workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        if let Some(d) = tensor_engine_runtime::GroupedRows::select(op) {
            grouped_count(d)?;
            return Some(4);
        }
        self.workspace(op)
    }

    fn supports_binary_upload(&self, op: &DeviceOp<'_>) -> bool {
        binary_upload_code(op).is_some()
    }

    fn enqueue_binary_upload(
        &mut self,
        op: &DeviceOp<'_>,
        resident: &GraphBuffer,
        upload: BufferView<'_>,
        upload_first: bool,
    ) -> Result<GraphBuffer, TensorError> {
        let bytes = op.output.byte_size(1)?;
        if !resident.is_on(self) || resident.len < bytes || upload.byte_len() != bytes {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal binary upload",
            ));
        }
        let code = binary_upload_code(op)
            .ok_or_else(|| error(ErrorCode::InvalidGraph, "unsupported binary upload"))?;
        let out = self.upload(upload)?;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.binary_upload,
                &[&resident.buffer, &out.buffer],
                &[code, upload_first as u32],
                [bytes / 4, 1, 1],
            );
            Ok(())
        })?;
        Ok(out)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        let start = crate::timeline::start();
        let buffer = self.graph_buffer_with(data.as_slice::<i8>()?)?;
        crate::timeline::copied(start, "up", buffer.len);
        self.pool.upload(buffer.len);
        Ok(buffer)
    }

    fn prefetch_input(
        &mut self,
        data: BufferView<'_>,
        limit: usize,
    ) -> Result<Option<GraphBuffer>, TensorError> {
        if data.byte_len() > limit {
            return Ok(None);
        }
        // Flush the preceding producer without a wait. The host fills a
        // distinct shared allocation while the GPU processes that batch.
        self.pending.borrow_mut().commit();
        tensor_engine_runtime::Device::upload(self, data).map(Some)
    }

    fn download(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        self.wait()?;
        // SAFETY: wait completed all writes to the buffer.
        unsafe { buffer.read_completed(data) }
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let result = self.enqueue(op, inputs);
        // Also after an error, so that it does not affect the next operation.
        let waited = self.wait();
        let result = result?;
        waited.map(|()| result)
    }

    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        if inputs
            .iter()
            .any(|input| input.buffer.device() != self.device)
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "buffer belongs to another Metal device",
            ));
        }
        let buffers: Vec<&SharedBuffer> = inputs.iter().map(|input| &input.buffer).collect();
        if let Some(d) = tensor_engine_runtime::GroupedRows::select(op) {
            check_lengths(op, inputs)?;
            let groups = grouped_count(d)
                .ok_or_else(|| error(ErrorCode::ShapeMismatch, "grouped grid overflow"))?;
            let out = self.graph_buffer(op.output.byte_size(1)?)?;
            self.queued(|device, queue| {
                device.groups(
                    &*queue.encoder()?,
                    device
                        .grouped_rows_simd
                        .as_ref()
                        .filter(|_| {
                            d.k.is_multiple_of(8) && d.n.is_multiple_of(32) && d.pairs > d.choices
                        })
                        .unwrap_or(&device.grouped_rows),
                    &[
                        buffers[0],
                        buffers[1],
                        buffers[2],
                        &out.buffer,
                        &device.invalid_index,
                    ],
                    &[d.matrices, d.choices, d.k, d.n, d.broadcast, d.pairs],
                    groups,
                );
                Ok(())
            })?;
            return Ok(out);
        }
        if let Some(value) = super::double::scalar(op) {
            check_lengths(op, inputs)?;
            return self.graph_buffer_with(&[value]);
        }
        if let Some(args) = super::double::select(op) {
            check_lengths(op, inputs)?;
            let bytes = op.output.byte_size(op.rows)?;
            let out = self.graph_buffer(bytes)?;
            self.queued(|device, queue| {
                device.step(
                    &*queue.encoder()?,
                    &device.double,
                    &[
                        buffers[0],
                        buffers.get(1).unwrap_or(&buffers[0]),
                        &out.buffer,
                    ],
                    &args,
                    [bytes / 8, 1, 1],
                );
                Ok(())
            })?;
            return Ok(out);
        }
        if let Some(product) = Product::select(op) {
            check_lengths(op, inputs)?;
            let out = self.graph_buffer(op.output.byte_size(op.rows)?)?;
            self.queued(|device, queue| {
                device.product(queue, &product, [buffers[0], buffers[1], &out.buffer])
            })?;
            return Ok(out);
        }
        if Kernel::select(op).is_none()
            && let Some(call) = Call::select(op).filter(|call| self.operators.support(call))
        {
            check_lengths(op, inputs)?;
            let out = self.graph_buffer(op.output.byte_size(op.rows)?)?;
            self.queued(|device, queue| {
                device.operator(&queue.encoder()?, op, &call, &buffers, &out)
            })?;
            return Ok(out);
        }
        match Kernel::bind(op, inputs.iter().map(|input| input.len))? {
            Kernel::Scalar(value) => self.graph_buffer_with(&[value]),
            Kernel::Elementwise {
                op: code,
                width,
                lhs,
                rhs,
            } => {
                let bytes = op.output.byte_size(op.rows)?;
                let out = self.graph_buffer(bytes)?;
                let params = [
                    code as u32,
                    width,
                    lhs.width,
                    lhs.stride,
                    rhs.width,
                    rhs.stride,
                ];
                self.queued(|device, queue| {
                    device.step(
                        &*queue.encoder()?,
                        &device.elementwise,
                        &[
                            buffers[0],
                            buffers.get(1).unwrap_or(&buffers[0]),
                            &out.buffer,
                        ],
                        &params,
                        [bytes / 4, 1, 1],
                    );
                    Ok(())
                })?;
                Ok(out)
            }
            Kernel::MatMul { .. } => unreachable!("selected above"),
        }
    }

    fn commit_prefix(&mut self) -> bool {
        self.pending.borrow_mut().commit();
        true
    }

    fn wait_prefix(&mut self) -> Result<(), TensorError> {
        // Leave the current encoder open. Only a full wait may advance
        // the host-write epoch or inspect the shared invalid-index flag.
        if self.pending.borrow().has_open_command() {
            self.pending.borrow_mut().wait_committed()
        } else {
            self.wait()
        }
    }

    fn finish(&mut self) -> Result<(), TensorError> {
        let result = self.wait();
        self.pool.trim(&mut self.trimmed);
        result
    }
}

impl Device {
    /// Waits for the queued operations of graphs.
    fn wait(&mut self) -> Result<(), TensorError> {
        if self.pending.borrow().is_idle() {
            return Ok(());
        }
        let result = self
            .pending
            .borrow_mut()
            .wait_with_transfers(Some(&self.pool));
        self.pool.finished();
        // SAFETY: the GPU has finished all operations. The buffer has one
        // number, and only the GPU and this function use it.
        let is_invalid = unsafe { self.invalid_index.contents().cast::<u32>().replace(0) } != 0;
        result?;
        if is_invalid {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "index is out of range on the device",
            ));
        }
        Ok(())
    }

    /// Encodes one operation.
    pub(super) fn queued(
        &self,
        encode: impl FnOnce(&Self, &mut Queue) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        let mut queue = self.pending.borrow_mut();
        encode(self, &mut queue)?;
        queue.submit();
        Ok(())
    }

    /// For the result of an operation.
    pub(super) fn graph_buffer(&self, len: usize) -> Result<GraphBuffer, TensorError> {
        let buffer = match self.pool.take(len, false) {
            Some(buffer) => buffer,
            None => self.empty_buffer(len)?,
        };
        Ok(self.graph_value(buffer, len))
    }

    fn graph_buffer_with<T: Copy>(&self, values: &[T]) -> Result<GraphBuffer, TensorError> {
        let len = size_of_val(values);
        let buffer = match self.pool.take(len, !self.pending.borrow().is_idle()) {
            Some(buffer) => {
                // SAFETY: the buffer has at least `len` bytes, and the GPU
                // has finished the operations that used it.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        values.as_ptr(),
                        buffer.contents().as_ptr().cast(),
                        values.len(),
                    );
                }
                buffer
            }
            None => self.buffer_with(values)?,
        };
        Ok(self.graph_value(buffer, len))
    }

    fn graph_value(&self, buffer: SharedBuffer, len: usize) -> GraphBuffer {
        self.pool.allocate(len);
        GraphBuffer {
            buffer,
            len,
            pool: self.pool.clone(),
            identity: Default::default(),
            owner: None,
        }
    }
}

/// Every operand must be inside of its buffer.
pub(super) fn check_lengths(op: &DeviceOp<'_>, inputs: &[&GraphBuffer]) -> Result<(), TensorError> {
    if inputs.len() != op.operands.len() {
        return Err(error(
            ErrorCode::InputMismatch,
            "wrong device operand count",
        ));
    }
    for (input, operand) in inputs.iter().zip(op.operands) {
        let rows = if operand.is_constant { 1 } else { op.rows };
        if input.len < operand.offset + operand.descriptor.byte_size(rows)? {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "device operand is too short",
            ));
        }
    }
    Ok(())
}

impl tensor_engine_runtime::ResidentStorage for GraphBuffer {
    fn storage(&self) -> (&tensor_engine_runtime::StorageIdentity, usize) {
        let root = self.owner.as_deref().unwrap_or(self);
        (&root.identity, root.len)
    }
    fn is_view(&self) -> bool {
        self.owner.is_some()
    }
}

impl GraphBuffer {
    /// Whether the buffer can be an input of this device.
    pub fn is_on(&self, device: &Device) -> bool {
        self.buffer.device() == device.device
    }

    /// Read an immutable result even after its queue has been dropped.
    ///
    /// # Safety
    /// All GPU writes must have completed successfully before this call.
    pub unsafe fn read_completed(&self, data: &mut [u8]) -> Result<(), TensorError> {
        if self.len != data.len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal graph download",
            ));
        }
        // SAFETY: the GPU has finished all operations, so the shared storage
        // is initialized for this length, and nothing writes to it.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self.buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(self.buffer.offset),
                data.len(),
            )
        };
        let start = crate::timeline::start();
        data.copy_from_slice(bytes);
        crate::timeline::copied(start, "down", data.len());
        self.pool.download(data.len());
        Ok(())
    }
}

impl Device {
    /// Enable before creating graph buffers. Tracks logical copies in shared
    /// memory and live graph bytes, including retained results and weights.
    pub fn trace_graph_memory(&mut self) {
        self.pool.enable_trace();
    }
    /// Cumulative uploads, downloads and high-water mark since tracing began.
    pub fn graph_memory(&self) -> (u64, u64, usize) {
        self.pool.stats()
    }
}

fn grouped_count(d: tensor_engine_runtime::GroupedRows) -> Option<usize> {
    Some(
        d.n.div_ceil(32)
            .checked_mul(d.matrices)?
            .checked_mul(d.pairs.div_ceil(32))? as usize,
    )
}
