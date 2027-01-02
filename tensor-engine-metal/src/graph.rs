use super::{Device, GraphBuffer, Queue, SharedBuffer, error, product::Product};
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLResource};
use tensor_engine_core::{BufferView, DType, ErrorCode, TensorError};
use tensor_engine_runtime::{
    DeviceOp, GroupedRows,
    dense::{Kernel, binary_upload_code},
    strided::Call,
};

impl tensor_engine_runtime::Device for Device {
    fn grouped_row_dispatches(&self) -> Option<u64> {
        Some(Device::grouped_row_dispatches(self))
    }

    type Buffer = GraphBuffer;

    fn resident_fusion(
        &self,
        graph: &tensor_engine_ir::ResolvedGraph<'_>,
        rows: usize,
    ) -> Option<Box<dyn tensor_engine_runtime::Fusion<Self> + Send>> {
        Some(Box::new(super::Expressions::new(graph, rows)))
    }

    fn supports_rank_one_scan(&self) -> bool {
        self.scan_supported()
    }

    fn enqueue_scan(
        &mut self,
        shape: [usize; 4],
        inputs: &[&Self::Buffer],
        offsets: [usize; 6],
    ) -> Result<(Self::Buffer, Self::Buffer), TensorError> {
        let inputs = inputs.try_into().map_err(|_| {
            error(
                ErrorCode::InputMismatch,
                "expected six rank-one scan inputs",
            )
        })?;
        self.encode_rank_one_scan(shape, inputs, Some(offsets))
    }

    fn compact_indices(
        &mut self,
        ids: &GraphBuffer,
        count: usize,
        blocks: usize,
    ) -> Result<(Vec<u32>, GraphBuffer), TensorError> {
        let args = [super::to_u32(count)?, super::to_u32(blocks)?];
        if count == 0
            || blocks == 0
            || ids.len != count * 4
            || !ids.pool.same_queue(&self.pool)
            || !ids.buffer.offset.is_multiple_of(4)
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal weight indices",
            ));
        }
        if self.compact_indices.maxTotalThreadsPerThreadgroup() < 256 {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "Metal index group too large",
            ));
        }
        let ranks = self.graph_buffer(ids.len)?;
        let capacity = count.min(blocks);
        let list = self.graph_buffer((capacity + 1) * 4)?;
        self.queued(|device, queue| {
            device.groups(
                &*queue.encoder()?,
                &device.compact_indices,
                &[
                    &ids.buffer,
                    &ranks.buffer,
                    &list.buffer,
                    &device.invalid_index,
                ],
                &args,
                1,
            );
            Ok(())
        })?;
        self.wait()?;
        let start = crate::timeline::start();
        let words = list.buffer.contents().cast::<u32>().as_ptr();
        // SAFETY: list is a fresh, aligned graph allocation (not a slice).
        // The completed dispatch wrote the count at word zero.
        let n = unsafe { words.read() } as usize;
        if n == 0 || n > capacity {
            return Err(error(ErrorCode::Internal, "invalid Metal distinct count"));
        }
        // SAFETY: only the sorted prefix was initialized. The kernel wrote
        // that many distinct IDs and the list is still exclusively held.
        let unique = unsafe { std::slice::from_raw_parts(words.add(1), n) }.to_vec();
        crate::timeline::copied(start, "down", (n + 1) * 4);
        self.pool.download((n + 1) * 4);
        Ok((unique, ranks))
    }

    fn lookup_blocks(
        &mut self,
        ids: &GraphBuffer,
        count: usize,
        blocks: usize,
        slots: &[u32],
        hand: usize,
    ) -> Result<(Vec<(u32, u32)>, usize, GraphBuffer), TensorError> {
        let args = [
            super::to_u32(count)?,
            super::to_u32(blocks)?,
            super::to_u32(slots.len())?,
            super::to_u32(hand)?,
        ];
        if count == 0
            || blocks == 0
            || hand >= slots.len()
            || ids.len != count * 4
            || !ids.pool.same_queue(&self.pool)
            || !ids.buffer.offset.is_multiple_of(4)
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal block lookup",
            ));
        }
        if self.lookup_blocks.maxTotalThreadsPerThreadgroup() < 256 {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "Metal block lookup group too large",
            ));
        }
        let keys = self.upload(BufferView::from_slice(slots))?;
        let used = self.graph_buffer(size_of_val(slots))?;
        let ranks = self.graph_buffer(ids.len)?;
        let list = self.graph_buffer((slots.len() + 1) * 8)?;
        self.queued(|device, queue| {
            device.groups(
                &*queue.encoder()?,
                &device.lookup_blocks,
                &[
                    &ids.buffer,
                    &keys.buffer,
                    &used.buffer,
                    &ranks.buffer,
                    &list.buffer,
                    &device.invalid_index,
                ],
                &args,
                1,
            );
            Ok(())
        })?;
        self.wait()?;
        let start = crate::timeline::start();
        let ptr = list.buffer.contents().cast::<u32>().as_ptr();
        // SAFETY: the completed dispatch initializes both header words
        // even on capacity failure. The list is a new aligned allocation.
        let [misses, total] = unsafe { [ptr.read(), ptr.add(1).read()] };
        if total == 0 {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "distinct weights exceed Metal cache capacity",
            ));
        }
        if misses > total || total as usize > slots.len().min(count) {
            return Err(error(
                ErrorCode::Internal,
                "invalid Metal block lookup counts",
            ));
        }
        // SAFETY: only the prefix with a complete pair per miss is initialized.
        let pairs =
            unsafe { std::slice::from_raw_parts(ptr.add(2).cast::<[u32; 2]>(), misses as usize) };
        let result = pairs.iter().map(|&[id, slot]| (id, slot)).collect();
        let downloaded = (1 + pairs.len()) * 8;
        crate::timeline::copied(start, "down", downloaded);
        self.pool.download(downloaded);
        Ok((result, total as usize, ranks))
    }

    fn selection_bytes(&self, buffer: &GraphBuffer) -> Option<usize> {
        buffer.pool.same_queue(&self.pool).then_some(buffer.len)
    }

    fn pack_rows(
        &mut self,
        features: &GraphBuffer,
        ranks: &GraphBuffer,
        rows: usize,
        window: std::ops::Range<u32>,
    ) -> Result<(usize, GraphBuffer, GraphBuffer, GraphBuffer), TensorError> {
        let args = [super::to_u32(rows)?, window.start, window.end];
        if rows == 0
            || window.is_empty()
            || ranks.len != rows * 4
            || features.len == 0
            || !features.len.is_multiple_of(rows * 4)
            || [features, ranks]
                .iter()
                .any(|b| !b.pool.same_queue(&self.pool) || !b.buffer.offset.is_multiple_of(4))
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal row selection",
            ));
        }
        if self.window_positions.maxTotalThreadsPerThreadgroup() < 256 {
            return Err(error(
                ErrorCode::ResourceExhausted,
                "Metal row selection group too large",
            ));
        }
        let row_bytes = features.len / rows;
        let params = [super::to_u32(row_bytes / 4)?, window.start];
        let list = self.graph_buffer(ranks.len + 4)?;
        self.queued(|device, queue| {
            device.groups(
                &*queue.encoder()?,
                &device.window_positions,
                &[&ranks.buffer, &list.buffer],
                &args,
                1,
            );
            Ok(())
        })?;
        self.wait()?;
        let start = crate::timeline::start();
        // SAFETY: the completed dispatch always writes the first aligned
        // word. The remaining row positions stay on the device.
        let count = unsafe { list.buffer.contents().cast::<u32>().as_ptr().read() } as usize;
        crate::timeline::copied(start, "down", 4);
        self.pool.download(4);
        if count == 0 || count > rows {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "empty or invalid Metal row selection",
            ));
        }
        let packed = self.graph_buffer(count * row_bytes)?;
        let local = self.graph_buffer(count * 4)?;
        let positions = self.graph_buffer(count * 4)?;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.pack_rows,
                &[
                    &features.buffer,
                    &ranks.buffer,
                    &list.buffer,
                    &packed.buffer,
                    &local.buffer,
                    &positions.buffer,
                ],
                &params,
                [row_bytes / 4, count, 1],
            );
            Ok(())
        })?;
        self.wait()?;
        Ok((count, packed, local, positions))
    }

    fn scatter_rows(
        &mut self,
        output: &mut GraphBuffer,
        positions: &GraphBuffer,
        values: &GraphBuffer,
        count: usize,
    ) -> Result<(), TensorError> {
        super::to_u32(count)?;
        if count == 0
            || positions.len != count * 4
            || values.len == 0
            || !values.len.is_multiple_of(count * 4)
            || output.owner.is_some()
            || output.len < values.len
            || [&*output, positions, values]
                .iter()
                .any(|b| !b.pool.same_queue(&self.pool) || !b.buffer.offset.is_multiple_of(4))
        {
            return Err(error(ErrorCode::InvalidBuffer, "invalid Metal row scatter"));
        }
        let row_bytes = values.len / count;
        if !output.len.is_multiple_of(row_bytes) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "misaligned Metal row scatter",
            ));
        }
        let args = [
            super::to_u32(row_bytes / 4)?,
            super::to_u32(output.len / row_bytes)?,
        ];
        output.packed = None;
        self.queued(|device, queue| {
            device.step(
                &*queue.encoder()?,
                &device.scatter_rows,
                &[
                    &positions.buffer,
                    &values.buffer,
                    &output.buffer,
                    &device.invalid_index,
                ],
                &args,
                [row_bytes / 4, count, 1],
            );
            Ok(())
        })?;
        self.wait()
    }

    fn weight_bank(&mut self, bytes: usize) -> Result<GraphBuffer, TensorError> {
        if bytes == 0 {
            return Err(error(ErrorCode::InvalidBuffer, "empty Metal weight bank"));
        }
        self.wait()?;
        let bank = self.graph_buffer(bytes)?;
        // SAFETY: no outstanding GPU operations and the bank exclusively
        // owns this allocation. Initialize unused slots even on pool reuse.
        unsafe {
            bank.buffer
                .contents()
                .cast::<u8>()
                .as_ptr()
                .write_bytes(0, bytes)
        };
        Ok(bank)
    }

    fn write_blocks(
        &mut self,
        bank: &mut GraphBuffer,
        offset: usize,
        src: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let data = src.as_slice::<u8>()?;
        if !bank.pool.same_queue(&self.pool)
            || bank.owner.is_some()
            || offset > bank.len
            || data.len() > bank.len - offset
        {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid Metal weight patch",
            ));
        }
        self.wait()?;
        let start = crate::timeline::start();
        bank.packed = None;
        // SAFETY: this queue is idle, the range is checked and the caller
        // has exclusive access to the owning bank, not a view.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                bank.buffer.contents().cast::<u8>().as_ptr().add(offset),
                data.len(),
            );
        }
        crate::timeline::copied(start, "up", data.len());
        self.pool.upload(data.len());
        Ok(())
    }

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
        if unique {
            std::sync::Arc::get_mut(target).unwrap().packed = None;
        }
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
            slot: None,
            buffer: SharedBuffer {
                raw: source.buffer.raw.clone(),
                offset,
            },
            len,
            pool: source.pool.clone(),
            identity: Default::default(),
            packed: None,
            owner: Some(source.owner.as_ref().unwrap_or(source).clone()),
        })))
    }

    fn set_resident_pool_limit(&mut self, bytes: Option<usize>) {
        self.pool.set_limit(bytes);
    }

    fn resident_pool_stats(&self) -> Option<tensor_engine_runtime::ResidentPoolStats> {
        Some(self.pool.stats_physical())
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

    fn accumulate_matmul(
        &mut self,
        shape: (usize, usize, usize),
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        let (m, k, n) = check_dense_panel(self, shape, [x, w, out], size_of::<f32>())?;
        let mut product = Product::new(m, k, n, 0);
        product.accumulate = 1;
        let submitted =
            self.queued(|d, q| d.product(q, &product, [&x.buffer, &w.buffer, &out.buffer]));
        submitted.and(self.wait())?;
        Ok(true)
    }

    fn accumulate_matmul_f64(
        &mut self,
        shape: (usize, usize, usize),
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        let (m, k, n) = check_dense_panel(self, shape, [x, w, out], size_of::<f64>())?;
        let elements = out.len / size_of::<f64>();
        super::to_u32(elements)?;
        let mut args = tensor_engine_runtime::strided::Wide::direct(DType::Float64, m, k, n);
        args.space.op = 8; // Soft-double product followed by one binary64 addition.
        let submitted = self.queued(|d, q| {
            d.step(
                &*q.encoder()?,
                &d.double,
                &[&x.buffer, &w.buffer, &out.buffer],
                &args,
                [elements, 1, 1],
            );
            Ok(())
        });
        submitted.and(self.wait())?;
        Ok(true)
    }

    fn accumulate_quantized(
        &mut self,
        op: &DeviceOp<'_>,
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        let Some(Call::Bytes(call)) = Call::select(op) else {
            return Ok(false);
        };
        let [a, b] = op.operands else {
            return Ok(false);
        };
        if call.matrices != 0
            || a.is_constant
            || !b.is_constant
            || a.descriptor.shape != [call.k as usize]
            || op.output.shape != [call.m as usize]
            || op.rows == 0
            || op.rows != call.rows as usize
        {
            return Ok(false);
        }
        check_panel_buffers(
            self,
            [x, w, out],
            [
                a.descriptor.byte_size(op.rows)?,
                b.descriptor.byte_size(1)?,
                op.output.byte_size(op.rows)?,
            ],
        )?;
        let submitted = self.queued(|d, q| {
            d.bytes(
                &q.encoder()?,
                &call,
                &[&x.buffer, &w.buffer],
                &out.buffer,
                true,
            )
        });
        submitted.and(self.wait())?;
        Ok(true)
    }

    fn selected_workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        if let Some(d) = GroupedRows::select(op) {
            self.row_grid(d)?;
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
        let mut buffer = self.graph_buffer_with(data.as_slice::<i8>()?)?;
        if self.packed_products.is_some() && buffer.len >= 32768 {
            buffer.packed = Some(Default::default());
        }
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
        if let Some(d) = GroupedRows::select(op) {
            check_lengths(op, inputs)?;
            if inputs.iter().any(|v| !v.pool.same_queue(&self.pool)) {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "selected rows belong to another queue",
                ));
            }
            let (groups, grouped) = self
                .row_grid(d)
                .ok_or_else(|| error(ErrorCode::ShapeMismatch, "unsupported selected row grid"))?;
            let out = self.graph_buffer(op.output.byte_size(1)?)?;
            self.queued(|device, queue| {
                let pipeline = if grouped {
                    device
                        .grouped_rows_simd
                        .as_ref()
                        .filter(|_| d.k.is_multiple_of(8) && d.n.is_multiple_of(32))
                        .unwrap_or(&device.grouped_rows)
                } else {
                    &device.selected_rows
                };
                device.groups(
                    &*queue.encoder()?,
                    pipeline,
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
            self.grouped_dispatches += u64::from(grouped);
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
                device.graph_product(queue, &product, inputs[0], inputs[1], &out)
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
                let params = [
                    code as u32,
                    width,
                    lhs.width,
                    lhs.stride,
                    rhs.width,
                    rhs.stride,
                ];
                if self.bindings.enabled {
                    let (slot, dispatch) =
                        self.bindings
                            .dense(&self.elementwise, op.id.index(), params, bytes / 4);
                    let out = self.slot_buffer(bytes, Some(slot))?;
                    self.queued(|d, q| {
                        d.prepared_step(
                            q,
                            &d.elementwise,
                            &[
                                buffers[0],
                                buffers.get(1).unwrap_or(&buffers[0]),
                                &out.buffer,
                            ],
                            &dispatch,
                        )
                    })?;
                    return Ok(out);
                }
                let out = self.graph_buffer(bytes)?;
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
    // Metal kernels flatten (column tile, matrix, route window) into a
    // single uint threadgroup index. Never wrap the grid on large banks.
    fn row_grid(&self, d: GroupedRows) -> Option<(usize, bool)> {
        let tiles = d.n.div_ceil(32);
        if self.group_rows
            && d.prefer_grouped()
            && self.grouped_rows.maxTotalThreadsPerThreadgroup() >= 256
            && let Some(count) = tiles
                .checked_mul(d.matrices)
                .and_then(|v| v.checked_mul(d.pairs.div_ceil(32)))
        {
            return Some((count as usize, true));
        }
        let count = tiles.checked_mul(d.pairs)?;
        (self.selected_rows.maxTotalThreadsPerThreadgroup() >= 256)
            .then_some((count as usize, false))
    }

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
        // SAFETY: the GPU has finished all operations using this flag.
        result.and(unsafe { super::queue::check_indices(&self.invalid_index) })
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
        self.slot_buffer(len, None)
    }
    pub(super) fn slot_buffer(
        &self,
        len: usize,
        slot: Option<u64>,
    ) -> Result<GraphBuffer, TensorError> {
        let (buffer, fresh) = match self.pool.take_slot(len, false, slot) {
            Some(buffer) => (buffer, false),
            None => (self.empty_buffer(len)?, true),
        };
        let mut value = self.graph_value(buffer, len, fresh);
        value.slot = slot;
        Ok(value)
    }

    fn graph_buffer_with<T: Copy>(&self, values: &[T]) -> Result<GraphBuffer, TensorError> {
        let len = size_of_val(values);
        let (buffer, fresh) = match self.pool.take(len, !self.pending.borrow().is_idle()) {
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
                (buffer, false)
            }
            None => (self.buffer_with(values)?, true),
        };
        Ok(self.graph_value(buffer, len, fresh))
    }

    fn graph_value(&self, buffer: SharedBuffer, len: usize, fresh: bool) -> GraphBuffer {
        self.pool.allocate(len, fresh.then(|| buffer.length()));
        GraphBuffer {
            slot: None,
            buffer,
            len,
            pool: self.pool.clone(),
            identity: Default::default(),
            packed: None,
            owner: None,
        }
    }
}

fn check_dense_panel(
    device: &Device,
    (m, k, n): (usize, usize, usize),
    buffers: [&GraphBuffer; 3],
    word: usize,
) -> Result<(u32, u32, u32), TensorError> {
    if m == 0 || k == 0 || n == 0 {
        return Err(error(ErrorCode::InvalidBuffer, "empty Metal K panel"));
    }
    let bytes = |a: usize, b: usize| {
        a.checked_mul(b)
            .and_then(|v| v.checked_mul(word))
            .ok_or_else(|| error(ErrorCode::SizeOverflow, "Metal K panel size overflow"))
    };
    check_panel_buffers(device, buffers, [bytes(m, k)?, bytes(k, n)?, bytes(m, n)?])?;
    Ok((super::to_u32(m)?, super::to_u32(k)?, super::to_u32(n)?))
}

fn check_panel_buffers(
    device: &Device,
    buffers: [&GraphBuffer; 3],
    lengths: [usize; 3],
) -> Result<(), TensorError> {
    // All three bindings are dense allocations on this ordered queue.
    // An in-place write may not modify either input or a resident view.
    let [x, w, out] = buffers;
    if buffers
        .into_iter()
        .zip(lengths)
        .any(|(b, len)| b.len != len || b.owner.is_some() || !b.pool.same_queue(&device.pool))
        || [x, w]
            .iter()
            .any(|b| std::ptr::eq(&*b.buffer, &*out.buffer))
    {
        return Err(error(
            ErrorCode::InvalidBuffer,
            "invalid Metal K panel buffers",
        ));
    }
    Ok(())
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
        if input.len.saturating_sub(operand.offset) < operand.descriptor.byte_size(rows)?
            || operand.offset > input.len
        {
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
    fn logical_bytes(&self) -> usize {
        self.len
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
        // SAFETY: all writes to this buffer are complete, so the logical
        // range is initialized and no writer races with this read.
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
