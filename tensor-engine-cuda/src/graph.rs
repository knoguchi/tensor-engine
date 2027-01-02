#[cfg(not(te_rocm))]
mod observation;
pub(super) mod pool;
use super::{BLOCK, Device, driver_error, error};
use cudarc::cublas::Gemm;
use cudarc::driver::{
    CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, sys,
};
use cudarc::driver::{CudaEvent, PinnedHostSlice};
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};
use tensor_engine_core::{BufferView, ErrorCode, TensorError};
use tensor_engine_ir::ValueId;
use tensor_engine_runtime::GroupedRows;
use tensor_engine_runtime::strided::Call;
use tensor_engine_runtime::{
    DeviceOp,
    dense::{Kernel, binary_upload_code},
};

// Keep at most one same-size intermediate across synchronous calls.
// Without the I/O allocations keeping the CUDA pool warm, synchronization
// can release all of its backing pages on every call.
pub(super) type Scratch = Arc<Mutex<Option<CudaSlice<f32>>>>;
// Staging larger inputs can cost more than the upload wait it removes.
// Pageable downloads benefit from draining producers over a wider range.
const MAX_QUEUED_INPUT: usize = 32 << 10;
const MAX_SCRATCH: usize = 16 << 20;

#[derive(Default)]
pub(super) enum Upload {
    #[default]
    Unused,
    Pageable,
    Pinned {
        host: PinnedHostSlice<i8>,
        used: usize,
    },
}

// Amortize the host copy over medium reads and bound pinned memory per device.
const MIN_READBACK: usize = 64 << 10;
const MAX_READBACK: usize = 1 << 20;
const READ_CHUNK: usize = 256 << 10;

#[derive(Default)]
pub(super) enum Readback {
    #[default]
    Unused,
    Pageable,
    Pinned(PinnedHostSlice<u8>),
}

impl Readback {
    fn read(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        if !(MIN_READBACK..=MAX_READBACK).contains(&data.len()) {
            return buffer.read(data);
        }
        if matches!(self, Self::Unused) {
            let ctx = buffer.words.stream().context();
            // SAFETY: initialize the entire allocation before using any prefix.
            *self = match unsafe { ctx.alloc_pinned_with_flags(MAX_READBACK, 0) } {
                Ok(mut host) => {
                    host.as_mut_slice()
                        .map_err(|e| driver_error("initialize graph readback", &e))?
                        .fill(0);
                    Self::Pinned(host)
                }
                Err(_) => Self::Pageable,
            };
        }
        let Self::Pinned(host) = self else {
            return buffer.read(data);
        };
        let staged = &mut host
            .as_mut_slice()
            .map_err(|e| driver_error("stage graph output", &e))?[..data.len()];
        if data.len() < 2 * READ_CHUNK {
            buffer.read(staged)?;
            data.copy_from_slice(staged);
            return Ok(());
        }
        if data.len() != buffer.bytes {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid CUDA graph download",
            ));
        }
        // SAFETY: as in GraphBuffer::read, only expose initialized logical bytes.
        let bytes = unsafe { buffer.words.transmute::<u8>(data.len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid CUDA buffer length"))?;
        let stream = buffer.words.stream();
        let mut previous: Option<(&[u8], &mut [u8])> = None;
        // Disjoint staging regions let the CPU consume the completed chunk
        // while the next DMA runs. Always fence before exposing its bytes.
        for (i, (dst, host)) in data
            .chunks_mut(READ_CHUNK)
            .zip(staged.chunks_mut(READ_CHUNK))
            .enumerate()
        {
            let start = i * READ_CHUNK;
            let src = bytes.slice(start..start + host.len());
            stream
                .memcpy_dtoh(&src, host)
                .map_err(|e| driver_error("queue graph readback", &e))?;
            if let Some((ready, out)) = previous {
                out.copy_from_slice(ready);
            }
            stream
                .synchronize()
                .map_err(|e| driver_error("wait for graph readback", &e))?;
            previous = Some((host, dst));
        }
        if let Some((ready, out)) = previous {
            out.copy_from_slice(ready);
        }
        Ok(())
    }
}

impl Upload {
    fn completed(&mut self) {
        if let Self::Pinned { used, .. } = self {
            *used = 0;
        }
    }
}

#[derive(Default)]
pub(super) struct InputQueue {
    queue: Option<(Arc<CudaStream>, CudaEvent)>,
}

impl InputQueue {
    fn submit(
        &mut self,
        compute: &Arc<CudaStream>,
        bytes: &[i8],
        limit: usize,
    ) -> Result<Option<GraphBuffer>, TensorError> {
        let len = bytes.len();
        if len == 0 || len > limit {
            return Ok(None);
        }
        if self.queue.is_none() {
            let ctx = compute.context();
            let stream = ctx
                .new_stream()
                .map_err(|e| driver_error("create input stream", &e))?;
            let done = ctx
                .new_event(None)
                .map_err(|e| driver_error("create input event", &e))?;
            self.queue = Some((stream, done));
        }
        let (copy, done) = self.queue.as_ref().unwrap();
        let words = len.div_ceil(4);
        // SAFETY: the transfer initializes every logical byte.
        let mut storage = unsafe { copy.alloc::<f32>(words) }
            .map_err(|e| driver_error("allocate prefetched input", &e))?;
        // SAFETY: the allocation includes padding to the next whole word.
        let mut dst = unsafe { storage.transmute_mut::<i8>(len) }.unwrap();
        // Let the CUDA driver stage pageable memory. Even a pinned caller
        // may reuse its bytes immediately on return, so fence just the copy.
        if let Err(e) = copy
            .memcpy_htod(bytes, &mut dst)
            .and_then(|()| done.record(copy))
            .and_then(|()| done.synchronize())
        {
            let _ = copy.synchronize();
            return Err(driver_error("prefetch graph input", &e));
        }
        // SAFETY: both queues belong to the same context. Transfer unique
        // ownership of the completed allocation with its original word count.
        let values = unsafe { compute.upgrade_device_ptr::<f32>(storage.leak(), words) };
        let mut buffer = GraphBuffer::from_values(values);
        buffer.bytes = len;
        Ok(Some(buffer))
    }
}

enum Storage {
    Owned,
    Pooled(pool::Lease),
    Borrowed,
    // A pointer into an immutable graph result, on its original stream.
    View(Arc<GraphBuffer>),
    Reusable(Scratch),
}

impl Storage {
    fn writable(&self) -> bool {
        matches!(self, Self::Owned | Self::Pooled(_))
    }
}

// The producer and the pool share each slot until the last reader or
// eviction. Only the pool can write, and only after regaining exclusivity.
#[derive(Default)]
pub(super) struct Prefetch {
    stream: Option<Arc<CudaStream>>,
    slots: Vec<Arc<PinnedHostSlice<u8>>>,
}

impl Prefetch {
    fn submit(&mut self, source: &mut GraphBuffer, limit: usize) -> Result<bool, TensorError> {
        if source.pending.is_some() {
            return Ok(false);
        }
        source.pending = self.queue(source, limit)?;
        Ok(source.pending.is_some())
    }

    fn queue(
        &mut self,
        source: &GraphBuffer,
        limit: usize,
    ) -> Result<Option<Arc<PinnedHostSlice<u8>>>, TensorError> {
        let size = source.bytes;
        if size == 0 || size > limit {
            return Ok(None);
        }
        let available = |s: &Arc<PinnedHostSlice<u8>>| Arc::strong_count(s) == 1;
        let mut used: usize = self.slots.iter().map(|s| s.len()).sum();
        // cudarc submits the entire pinned destination length, so a
        // larger slot would overread a smaller device allocation.
        let reusable = self
            .slots
            .iter()
            .position(|s| available(s) && s.len() == size);
        let index = if let Some(i) = reusable.filter(|_| used <= limit) {
            i
        } else {
            if used > limit - size {
                self.slots.retain(|s| !available(s));
                used = self.slots.iter().map(|s| s.len()).sum();
                if used > limit - size {
                    return Ok(None);
                }
            }
            let ctx = source.words.stream().context();
            // SAFETY: initialize all staging bytes before the first DMA.
            let Ok(mut slot) = (unsafe { ctx.alloc_pinned_with_flags(size, 0) }) else {
                return Ok(None);
            };
            slot.as_mut_slice()
                .map_err(|e| driver_error("initialize prefetch", &e))?
                .fill(0);
            self.slots.push(Arc::new(slot));
            self.slots.len() - 1
        };
        let producer = source.words.stream();
        if self.stream.is_none() {
            self.stream = Some(
                producer
                    .context()
                    .new_stream()
                    .map_err(|e| driver_error("create prefetch stream", &e))?,
            );
        }
        let copy = self.stream.as_ref().unwrap();
        copy.join(producer)
            .map_err(|e| driver_error("wait for graph producer", &e))?;
        // SAFETY: the producer writes the logical prefix before the event.
        let bytes = unsafe { source.words.transmute::<u8>(size) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid prefetch size"))?;
        let slot = &mut self.slots[index];
        // Pass the pinned allocation itself so cudarc records completion
        // on its event. A plain slice would lose that dependency.
        copy.memcpy_dtoh(&bytes, Arc::get_mut(slot).unwrap())
            .map_err(|e| driver_error("start graph prefetch", &e))?;
        Ok(Some(slot.clone()))
    }
}

impl tensor_engine_runtime::ResidentStorage for GraphBuffer {
    fn storage(&self) -> (&tensor_engine_runtime::StorageIdentity, usize) {
        match &self.storage {
            Storage::View(root) => root.storage(),
            _ => (&self.identity, self.bytes),
        }
    }
    fn logical_bytes(&self) -> usize {
        self.bytes
    }
    fn is_view(&self) -> bool {
        !self.storage.writable() || self.pending.is_some()
    }
}

/// Storage for one graph input or intermediate, bound to its CUDA stream.
/// Elements of any type are stored in whole 32-bit words.
pub struct GraphBuffer {
    pub(super) packed: Option<Box<std::sync::OnceLock<super::bf16::Weight>>>,
    identity: tensor_engine_runtime::StorageIdentity,
    words: ManuallyDrop<CudaSlice<f32>>,
    storage: Storage,
    pending: Option<Arc<PinnedHostSlice<u8>>>,
    bytes: usize,
}

impl Drop for GraphBuffer {
    fn drop(&mut self) {
        // Also fence an abandoned read before recycling scratch on error.
        let reusable = self.pending.take().is_none_or(|slot| slot.as_ptr().is_ok());
        crate::prepare_to_free(self.words.stream());
        // SAFETY: taken exactly once, only in Drop. leak releases cudarc's
        // stream and events without freeing the caller's allocation.
        let words = unsafe { ManuallyDrop::take(&mut self.words) };
        match &self.storage {
            Storage::Owned => (),
            Storage::Pooled(lease) => lease.release(words, reusable),
            Storage::Borrowed | Storage::View(_) => {
                words.leak();
            }
            Storage::Reusable(slot) => {
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(words);
            }
        }
    }
}

impl GraphBuffer {
    /// Whether this result was written to the requested device address.
    pub fn is_at(&self, address: sys::CUdeviceptr, bytes: usize) -> bool {
        matches!(self.storage, Storage::Borrowed)
            && self.bytes == bytes
            && self.values().device_ptr(self.words.stream()).0 == address
    }

    /// Read an allocation for a custom kernel on the graph stream.
    pub fn values(&self) -> &CudaSlice<f32> {
        &self.words
    }

    /// Wrap a result initialized in order on the graph stream.
    pub fn from_values(values: CudaSlice<f32>) -> Self {
        let bytes = values.len() * 4;
        Self {
            identity: Default::default(),
            packed: None,
            words: ManuallyDrop::new(values),
            pending: None,
            storage: Storage::Owned,
            bytes,
        }
    }

    /// Memory for a result, which the next kernel must initialize.
    pub(crate) fn uninit(stream: &Arc<CudaStream>, bytes: usize) -> Result<Self, TensorError> {
        // SAFETY: the caller queues a kernel that writes all of it before
        // anything reads it. A failed launch discards the allocation.
        let words = unsafe { stream.alloc::<f32>(bytes.div_ceil(4).max(1)) }
            .map_err(|e| driver_error("allocate graph output", &e))?;
        Ok(Self {
            identity: Default::default(),
            packed: None,
            words: ManuallyDrop::new(words),
            pending: None,
            storage: Storage::Owned,
            bytes,
        })
    }

    /// Whether kernels of `device` can use this buffer.
    pub fn is_on(&self, device: &Device) -> bool {
        Arc::ptr_eq(self.words.stream(), &device.stream)
    }

    /// Copies all bytes to the host, after the kernels that write them. Works
    /// on any thread, also when the device is in use or was closed.
    pub fn read(&self, data: &mut [u8]) -> Result<(), TensorError> {
        if self.bytes != data.len() {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid CUDA graph download",
            ));
        }
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: a producer initialized all of these bytes, and the
        // allocation has at least as many.
        let bytes = unsafe { self.words.transmute::<u8>(data.len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid CUDA buffer length"))?;
        let stream = self.words.stream();
        stream
            .memcpy_dtoh(&bytes, data)
            .and_then(|()| stream.synchronize())
            .map_err(|e| driver_error("download graph value", &e))
    }

    pub(crate) fn values_mut(&mut self) -> &mut CudaSlice<f32> {
        self.packed = None;
        &mut self.words
    }

    // Only private cache allocations use shorter logical lengths. Never
    // expose them as GraphBuffers, since values() sees the full allocation.
    pub(super) fn set_active_words(&mut self, words: usize) {
        assert!(words <= self.words.len());
        self.bytes = words * 4;
    }

    /// Without the padding of the last word.
    pub(crate) fn byte_len(&self) -> usize {
        self.bytes
    }
}

impl Device {
    /// Order the graph's reads and writes after the caller's stream.
    ///
    /// # Safety
    /// The stream belongs to this device's primary context.
    pub unsafe fn wait_for_caller(&self, stream: sys::CUstream) -> Result<(), TensorError> {
        let context = self.stream.context();
        context
            .bind_to_thread()
            .map_err(|e| driver_error("bind graph context", &e))?;
        if stream != self.stream.cu_stream() {
            // SAFETY: the caller owns the stream through this call.
            let caller = unsafe { context.wrap_borrowed_stream(stream) };
            self.stream
                .join(&caller)
                .map_err(|e| driver_error("wait for caller", &e))?;
        }
        Ok(())
    }

    /// Borrow whole, aligned words. Partial words need padded private storage.
    ///
    /// # Safety
    /// The device region must be accessible from the graph stream until
    /// the buffer and all work using it are finished. Inputs are initialized,
    /// outputs are exclusive and must be written before being read. The
    /// address must also satisfy the tensor type alignment (8 for Float64).
    pub unsafe fn borrow_graph_buffer(
        &self,
        address: sys::CUdeviceptr,
        bytes: usize,
    ) -> Option<GraphBuffer> {
        if bytes == 0 || !bytes.is_multiple_of(4) || !address.is_multiple_of(4) {
            return None;
        }
        // SAFETY: the region covers exactly this many words. GraphBuffer
        // relinquishes the pointer on all exits, including unwinding.
        let words = unsafe { self.stream.upgrade_device_ptr(address, bytes / 4) };
        Some(GraphBuffer {
            identity: Default::default(),
            packed: None,
            words: ManuallyDrop::new(words),
            pending: None,
            storage: Storage::Borrowed,
            bytes,
        })
    }

    /// Upload immutable storage outside the stream's scratch pool.
    #[cfg(not(te_rocm))]
    pub fn upload_shared_weight(
        &mut self,
        data: BufferView<'_>,
    ) -> Result<GraphBuffer, TensorError> {
        let mut buffer = GraphBuffer::uninit(&self.stream, data.byte_len())?;
        // SAFETY: the exclusive allocation covers the requested bytes, including a padded last word.
        let mut output = unsafe { buffer.words.transmute_mut::<u8>(data.byte_len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid shared weight length"))?;
        self.stream
            .memcpy_htod(data.as_slice::<u8>()?, &mut output)
            .map_err(|e| driver_error("upload shared weight", &e))
            .and(self.finish_graph_step())?;
        Ok(buffer)
    }

    /// Bind immutable storage in the same CUDA context to this stream.
    ///
    /// # Safety
    /// Initialization must have finished and no writer may modify the source.
    /// The caller must keep the allocation alive until queued reads drain.
    #[cfg(not(te_rocm))]
    pub unsafe fn bind_shared_weight(&self, source: &Arc<GraphBuffer>) -> Option<Arc<GraphBuffer>> {
        if self.stream.context().cu_ctx() != source.values().stream().context().cu_ctx() {
            return None;
        }
        if source.is_on(self) {
            return Some(source.clone());
        }
        let (address, _record) = source.words.device_ptr(source.words.stream());
        // SAFETY: the caller fences readers and the alias retains the storage owner.
        let mut alias = unsafe { self.borrow_graph_buffer(address, source.bytes)? };
        alias.storage = Storage::View(source.clone());
        Some(Arc::new(alias))
    }

    /// Route materialized results into caller buffers for one graph only.
    /// Unused destinations (views or duplicate outputs) must also be
    /// detached on errors and unwinding.
    pub fn with_graph_outputs<R>(
        &mut self,
        outputs: Vec<(ValueId, GraphBuffer)>,
        run: impl FnOnce(&mut Self) -> R,
    ) -> R {
        struct Reset<'a>(&'a mut Device);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                // The normal finish path drains even failed submissions.
                // An unwind can bypass it while kernels still use borrowed I/O.
                if std::thread::panicking() {
                    let _ = self.0.stream.synchronize();
                }
                self.0.graph_outputs.clear();
            }
        }
        // Charge any retained scratch against a same-sized output whose
        // private allocation we have eliminated. Drop it on shape changes.
        {
            let mut slot = self.graph_scratch.lock().unwrap_or_else(|e| e.into_inner());
            if slot
                .as_ref()
                .is_some_and(|w| !outputs.iter().any(|(_, b)| b.bytes == w.num_bytes()))
            {
                slot.take();
            }
        }
        self.graph_outputs = outputs;
        let guard = Reset(self);
        run(guard.0)
    }

    pub(super) fn resident_buffer(&self, bytes: usize) -> Result<GraphBuffer, TensorError> {
        Self::allocate_resident(
            &self.stream,
            self.graph_pool.as_ref(),
            self.recording.is_some(),
            bytes,
        )
    }

    fn allocate_resident(
        stream: &Arc<CudaStream>,
        pool: Option<&pool::Pool>,
        recording: bool,
        bytes: usize,
    ) -> Result<GraphBuffer, TensorError> {
        if let Some(pool) = pool.filter(|_| !recording) {
            return pool.allocate(stream, bytes);
        }
        GraphBuffer::uninit(stream, bytes)
    }

    pub(super) fn graph_output(&mut self, op: &DeviceOp<'_>) -> Result<GraphBuffer, TensorError> {
        let bytes = op.output.byte_size(op.rows)?;
        if let Some(i) = self.graph_outputs.iter().position(|(id, b)| {
            *id == op.id
                && b.bytes == bytes
                && b.is_on(self)
                && !matches!(b.storage, Storage::View(_))
        }) {
            return Ok(self.graph_outputs.swap_remove(i).1);
        }
        if self.graph_pool.is_some()
            || bytes > MAX_SCRATCH
            || !self.graph_outputs.iter().any(|(_, b)| b.bytes == bytes)
        {
            return self.resident_buffer(bytes);
        }
        let saved = self
            .graph_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let mut result = match saved {
            Some(words) if words.num_bytes() == bytes => GraphBuffer::from_values(words),
            _ => GraphBuffer::uninit(&self.stream, bytes)?,
        };
        result.storage = Storage::Reusable(self.graph_scratch.clone());
        Ok(result)
    }

    /// Copies `bytes` bytes of device memory of the caller, after the work
    /// queued on `stream` so far.
    ///
    /// # Safety
    ///
    /// `stream` is a valid stream of the primary context of this device. `data`
    /// belongs to that context, and is valid until the stream of this device
    /// has finished the copy.
    pub unsafe fn copy_from(
        &self,
        data: sys::CUdeviceptr,
        bytes: usize,
        stream: sys::CUstream,
    ) -> Result<GraphBuffer, TensorError> {
        let buffer = GraphBuffer::uninit(&self.stream, bytes)?;
        let context = self.stream.context();
        // SAFETY: guaranteed by the caller. The wrapper is dropped before the
        // function returns.
        let stream = unsafe { context.wrap_borrowed_stream(stream) };
        self.stream
            .join(&stream)
            .map_err(|e| driver_error("wait for the caller", &e))?;
        if bytes != 0 {
            let (target, _guard) = DevicePtr::device_ptr(buffer.values(), &self.stream);
            // SAFETY: the allocation has at least `bytes` bytes, and the rest
            // is guaranteed by the caller.
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    target,
                    data,
                    bytes,
                    self.stream.cu_stream(),
                )
            }
            .map_err(|e| driver_error("copy an input on the device", &e))?;
        }
        Ok(buffer)
    }

    /// Copies `bytes` bytes, all of a buffer, to device memory of the caller,
    /// before the work that is queued on `stream` later.
    ///
    /// # Safety
    ///
    /// As for [Self::copy_from]. `data` has room for `bytes` bytes.
    pub unsafe fn copy_to(
        &self,
        buffer: &GraphBuffer,
        data: sys::CUdeviceptr,
        bytes: usize,
        stream: sys::CUstream,
    ) -> Result<(), TensorError> {
        if buffer.bytes != bytes {
            return Err(error(
                ErrorCode::Internal,
                "unexpected size of a graph output",
            ));
        }
        let context = self.stream.context();
        context
            .bind_to_thread()
            .map_err(|e| driver_error("use the device", &e))?;
        if buffer.bytes != 0 {
            let (source, _guard) = DevicePtr::device_ptr(buffer.values(), &self.stream);
            // SAFETY: a producer initialized all of these bytes, and the rest
            // is guaranteed by the caller.
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    data,
                    source,
                    buffer.bytes,
                    self.stream.cu_stream(),
                )
            }
            .map_err(|e| driver_error("copy an output on the device", &e))?;
        }
        // SAFETY: as in `copy_from`.
        let stream = unsafe { context.wrap_borrowed_stream(stream) };
        stream
            .join(&self.stream)
            .map_err(|e| driver_error("make the caller wait", &e))
    }

    /// Dense F32 GEMV for custom CUDA graphs. Launch one (32, 8) block
    /// per 32 output columns with (x, weights, output, k: u32, n: u32).
    pub fn gemv_kernel(&self) -> &cudarc::driver::CudaFunction {
        &self.gemv
    }

    /// Stream shared by graph operations and custom kernels.
    pub fn graph_stream(&self) -> &Arc<cudarc::driver::CudaStream> {
        &self.stream
    }
}

fn scalar64(op: &DeviceOp<'_>) -> Option<f64> {
    match op.node {
        tensor_engine_ir::Node::Scalar {
            dtype: tensor_engine_core::DType::Float64,
            value,
        } if op.rows == 1
            && op.output.shape.is_empty()
            && op.operands.is_empty()
            && op.output.dtype == tensor_engine_core::DType::Float64 =>
        {
            Some(*value)
        }
        _ => None,
    }
}

pub(super) fn select(op: &DeviceOp<'_>) -> Option<Kernel> {
    let kernel = Kernel::select(op)?;
    // matmul_f32 uses a two-dimensional grid. CUDA grid Y is limited to 65535.
    if matches!(kernel, Kernel::MatMul { rows, .. } if rows.div_ceil(BLOCK) > 65535) {
        return None;
    }
    Some(kernel)
}

impl Device {
    fn accumulate_dense<T: super::Scalar + From<u8>>(
        &mut self,
        (m, k, n): (usize, usize, usize),
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError>
    where
        cudarc::cublas::CudaBlas: cudarc::cublas::Gemm<T>,
    {
        let Some(blas) = &self.blas else {
            return Ok(false);
        };
        if self.recording.is_some()
            || matches!(out.storage, Storage::View(_))
            || out.pending.is_some()
            || [m, k, n].iter().any(|&v| v == 0 || v > i32::MAX as usize)
        {
            return Ok(false);
        }
        for (buf, r, c) in [(x, m, k), (w, k, n), (&*out, m, n)] {
            if !buf.is_on(self)
                || !buf
                    .values()
                    .device_ptr(&self.stream)
                    .0
                    .is_multiple_of(align_of::<T>() as u64)
                || r.checked_mul(c).and_then(|v| v.checked_mul(size_of::<T>()))
                    != Some(buf.byte_len())
            {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "invalid CUDA accumulation buffer",
                ));
            }
        }
        let shape = super::product::Shape {
            rows: m as u32,
            k: k as u32,
            n: n as u32,
            period: 0,
        };
        let Some(cfg) = shape.dense_config(T::from(1)) else {
            return Ok(false);
        };
        {
            // SAFETY: checked stream, alignment and exact byte counts above.
            // The previous panel initialized all of the exclusive output.
            let (a, b, mut y) = unsafe {
                (
                    x.values().transmute::<T>(m * k).unwrap(),
                    w.values().transmute::<T>(k * n).unwrap(),
                    out.values_mut().transmute_mut::<T>(m * n).unwrap(),
                )
            };
            // SAFETY: column-major Wᵀ Xᵀ with beta = 1, in the same precision.
            unsafe { blas.gemm(cfg, &b, &a, &mut y) }
                .map_err(|e| error(ErrorCode::Internal, format!("cuBLAS accumulation: {e:?}")))?;
        }
        self.finish_graph_step()?;
        Ok(true)
    }

    fn finish_graph_step(&mut self) -> Result<(), TensorError> {
        self.stream
            .synchronize()
            .map_err(|e| driver_error("complete graph step", &e))?;
        self.graph_upload.completed();
        self.check_graph_status()
    }

    fn check_graph_status(&mut self) -> Result<(), TensorError> {
        if !std::mem::take(&mut self.check_status) {
            return Ok(());
        }
        let mut status = [0u32];
        self.stream
            .memcpy_dtoh(&self.status, &mut status[..])
            .and_then(|()| self.stream.synchronize())
            .map_err(|e| driver_error("read index status", &e))?;
        if status[0] == 0 {
            return Ok(());
        }
        self.stream
            .memset_zeros(&mut self.status)
            .map_err(|e| driver_error("reset index status", &e))?;
        Err(error(
            ErrorCode::IndexOutOfRange,
            "index is out of range on the device",
        ))
    }
}

impl tensor_engine_runtime::Device for Device {
    fn grouped_row_dispatches(&self) -> Option<u64> {
        Some(Device::grouped_row_dispatches(self))
    }

    #[cfg(not(te_rocm))]
    fn projection_dispatch_cost(&self) -> Option<(usize, usize)> {
        // See benchmarks/performance/shared-input-products/dispatch.py.
        // CUDA maps each side of a binary concatenation separately.
        Some((57_927, 2))
    }

    type Buffer = GraphBuffer;
    #[cfg(not(te_rocm))]
    fn region_stats(&self) -> tensor_engine_runtime::RegionStats {
        self.regions.as_ref().map(|r| r.stats).unwrap_or_default()
    }
    #[cfg(not(te_rocm))]
    fn enable_automatic_replay(&mut self) {
        self.enable_region_replay();
    }
    #[cfg(not(te_rocm))]
    fn region_replay_enabled(&self) -> bool {
        self.regions.is_some() && self.recording.is_none() && self.graph_outputs.is_empty()
    }
    #[cfg(not(te_rocm))]
    fn stage_region(
        &mut self,
        graph: u64,
        op: &DeviceOp<'_>,
        inputs: &[Arc<GraphBuffer>],
    ) -> Result<Option<Arc<GraphBuffer>>, TensorError> {
        self.stage_dense(graph, op, inputs)
    }
    #[cfg(not(te_rocm))]
    fn flush_region(&mut self) -> Result<(), TensorError> {
        if let Some(r) = &mut self.regions {
            r.flush(&self.stream)?;
        }
        Ok(())
    }
    #[cfg(not(te_rocm))]
    fn forget_regions(&mut self, graph: u64) {
        if let Some(r) = &mut self.regions {
            r.forget(graph);
        }
    }
    #[cfg(not(te_rocm))]
    fn discard_region(&mut self) {
        if let Some(r) = &mut self.regions {
            r.discard();
        }
    }

    #[cfg(not(te_rocm))]
    fn compact_indices(
        &mut self,
        ids: &GraphBuffer,
        count: usize,
        blocks: usize,
    ) -> Result<(Vec<u32>, GraphBuffer), TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA weight indices");
        let n = u32::try_from(count).map_err(|_| invalid())?;
        let bank = u32::try_from(blocks).map_err(|_| invalid())?;
        let bytes = count.checked_mul(4).ok_or_else(invalid)?;
        if n == 0 || bank == 0 || !ids.is_on(self) || ids.byte_len() != bytes {
            return Err(invalid());
        }
        if self.recording.is_some() {
            return Err(error(
                ErrorCode::InvalidGraph,
                "weight index readback during CUDA graph capture",
            ));
        }
        self.flush_region()?;
        let capacity = count.min(blocks);
        // SAFETY: the kernel always writes the count. Only the initialized
        // prefix of the request list is copied after checking the count.
        let mut requests = unsafe { self.stream.alloc::<u32>(capacity + 1) }
            .map_err(|e| driver_error("allocate weight requests", &e))?;
        let mut ranks = GraphBuffer::uninit(&self.stream, bytes)?;
        let mut launch = self.stream.launch_builder(&self.compact_indices);
        launch
            .arg(ids.values())
            .arg(&mut requests)
            .arg(ranks.values_mut())
            .arg(&n)
            .arg(&bank);
        // SAFETY: the single block uses one word per input and rank. There
        // are at most min(count, blocks) distinct valid IDs. On invalid IDs
        // the count is zero and the incomplete ranks are discarded.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("compact weight indices", &e))?;
        let mut len = [0u32];
        self.stream
            .memcpy_dtoh(&requests.slice(..1), &mut len[..])
            .map_err(|e| driver_error("read weight request count", &e))?;
        self.finish_graph_step()?;
        let len = len[0] as usize;
        if len == 0 {
            return Err(error(
                ErrorCode::IndexOutOfRange,
                "weight index outside bank",
            ));
        }
        if len > capacity {
            return Err(invalid());
        }
        let mut unique = Vec::new();
        unique
            .try_reserve_exact(len)
            .map_err(|e| error(ErrorCode::ResourceExhausted, e.to_string()))?;
        unique.resize(len, 0u32);
        self.stream
            .memcpy_dtoh(&requests.slice(1..len + 1), &mut unique[..])
            .and_then(|()| self.stream.synchronize())
            .map_err(|e| driver_error("read distinct weight IDs", &e))?;
        self.graph_kernel = Some("compact_indices");
        Ok((unique, ranks))
    }

    #[cfg(not(te_rocm))]
    fn lookup_blocks(
        &mut self,
        ids: &GraphBuffer,
        count: usize,
        blocks: usize,
        slots: &[u32],
        hand: usize,
    ) -> Result<(Vec<(u32, u32)>, usize, GraphBuffer), TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA weight lookup");
        let n = u32::try_from(count).map_err(|_| invalid())?;
        let bank = u32::try_from(blocks).map_err(|_| invalid())?;
        let capacity = u32::try_from(slots.len()).map_err(|_| invalid())?;
        if n == 0
            || bank == 0
            || hand >= slots.len()
            || !ids.is_on(self)
            || ids.byte_len() != count * 4
        {
            return Err(invalid());
        }
        if self.recording.is_some() {
            return Err(error(
                ErrorCode::InvalidGraph,
                "weight lookup during graph capture",
            ));
        }
        self.flush_region()?;
        let hand = hand as u32;
        let keys = self
            .stream
            .clone_htod(slots)
            .map_err(|e| driver_error("upload weight directory", &e))?;
        // SAFETY: lookup_blocks initializes all flags before scanning.
        let mut used = unsafe { self.stream.alloc::<u32>(slots.len()) }
            .map_err(|e| driver_error("allocate weight flags", &e))?;
        // SAFETY: lookup_blocks fills both counters. Read only the returned
        // pair prefix, never the unused tail.
        let mut requests = unsafe { self.stream.alloc::<u32>(2 + 2 * slots.len()) }
            .map_err(|e| driver_error("allocate cache misses", &e))?;
        let mut ranks = GraphBuffer::uninit(&self.stream, count * 4)?;
        let mut launch = self.stream.launch_builder(&self.lookup_blocks);
        launch
            .arg(ids.values())
            .arg(&keys)
            .arg(&mut used)
            .arg(&mut requests)
            .arg(ranks.values_mut())
            .arg(&n)
            .arg(&bank)
            .arg(&capacity)
            .arg(&hand);
        // SAFETY: one block scans count IDs, assigns at most capacity slots
        // and writes all ranks on success. Invalid selections discard ranks.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("lookup weight blocks", &e))?;
        let mut header = [0u32; 2];
        self.stream
            .memcpy_dtoh(&requests.slice(..2), &mut header[..])
            .map_err(|e| driver_error("read weight lookup counts", &e))?;
        self.finish_graph_step()?;
        let [distinct, misses] = header.map(|v| v as usize);
        if distinct == 0 {
            return Err(if misses == 0 {
                error(ErrorCode::IndexOutOfRange, "weight index outside bank")
            } else {
                error(
                    ErrorCode::ResourceExhausted,
                    "weight request exceeds device cache",
                )
            });
        }
        if distinct > count.min(slots.len()) || misses > distinct {
            return Err(invalid());
        }
        let mut pairs = Vec::new();
        if misses != 0 {
            let mut words = vec![0u32; 2 * misses];
            self.stream
                .memcpy_dtoh(&requests.slice(2..2 + words.len()), &mut words[..])
                .and_then(|()| self.stream.synchronize())
                .map_err(|e| driver_error("read missing weight IDs", &e))?;
            pairs.extend(
                words
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[id, slot]| (id, slot)),
            );
        }
        self.graph_kernel = Some("lookup_blocks");
        Ok((pairs, distinct, ranks))
    }

    #[cfg(not(te_rocm))]
    fn selection_bytes(&self, buffer: &GraphBuffer) -> Option<usize> {
        buffer.is_on(self).then_some(buffer.byte_len())
    }

    #[cfg(not(te_rocm))]
    fn pack_rows(
        &mut self,
        features: &GraphBuffer,
        ranks: &GraphBuffer,
        rows: usize,
        window: std::ops::Range<u32>,
    ) -> Result<(usize, GraphBuffer, GraphBuffer, GraphBuffer), TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA row selection");
        let n = u32::try_from(rows).map_err(|_| invalid())?;
        let index_bytes = rows.checked_mul(4).ok_or_else(invalid)?;
        if rows == 0
            || window.is_empty()
            || self.recording.is_some()
            || !features.is_on(self)
            || !ranks.is_on(self)
            || ranks.byte_len() != index_bytes
            || features.byte_len() == 0
            || !features.byte_len().is_multiple_of(index_bytes)
        {
            return Err(invalid());
        }
        self.flush_region()?;
        let width = features.byte_len() / index_bytes;
        let mut list = self
            .stream
            .alloc_zeros::<u32>(rows + 1)
            .map_err(|e| driver_error("allocate CUDA row positions", &e))?;
        let mut launch = self.stream.launch_builder(&self.window_positions);
        launch
            .arg(ranks.values())
            .arg(&mut list)
            .arg(&n)
            .arg(&window.start)
            .arg(&window.end);
        // SAFETY: each input row contributes at most one position. The list
        // has one extra word for the initially zero count.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (n.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("select CUDA row positions", &e))?;
        let mut header = [0u32];
        self.stream
            .memcpy_dtoh(&list.slice(..1), &mut header[..])
            .map_err(|e| driver_error("read CUDA row count", &e))?;
        self.finish_graph_step()?;
        let count = header[0];
        if count == 0 || count > n {
            return Err(invalid());
        }
        let bytes = count as usize * 4;
        let mut packed = GraphBuffer::uninit(&self.stream, bytes * width)?;
        let mut local = GraphBuffer::uninit(&self.stream, bytes)?;
        let mut positions = GraphBuffer::uninit(&self.stream, bytes)?;
        let mut launch = self.stream.launch_builder(&self.pack_rows);
        launch
            .arg(features.values())
            .arg(ranks.values())
            .arg(&list)
            .arg(packed.values_mut())
            .arg(local.values_mut())
            .arg(positions.values_mut())
            .arg(&count)
            .arg(&window.start)
            .arg(&width);
        // SAFETY: the completed prefix contains only in-range source rows.
        // One warp writes each packed row and both corresponding UInt32s.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (count.div_ceil(8).min(65535), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("pack CUDA rows", &e))?;
        self.finish_graph_step()?;
        self.graph_kernel = Some("pack_rows");
        Ok((count as usize, packed, local, positions))
    }

    #[cfg(not(te_rocm))]
    fn scatter_rows(
        &mut self,
        output: &mut GraphBuffer,
        positions: &GraphBuffer,
        values: &GraphBuffer,
        count: usize,
    ) -> Result<(), TensorError> {
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA row destinations");
        let n = u32::try_from(count).map_err(|_| invalid())?;
        let index_bytes = count.checked_mul(4).ok_or_else(invalid)?;
        if count == 0
            || self.recording.is_some()
            || !output.is_on(self)
            || !output.storage.writable()
            || output.pending.is_some()
            || !positions.is_on(self)
            || !values.is_on(self)
            || positions.byte_len() != index_bytes
            || values.byte_len() == 0
            || !values.byte_len().is_multiple_of(index_bytes)
        {
            return Err(invalid());
        }
        let width = values.byte_len() / index_bytes;
        let rows = output.byte_len() / (width * 4);
        if rows < count || !output.byte_len().is_multiple_of(width * 4) {
            return Err(invalid());
        }
        self.flush_region()?;
        let mut launch = self.stream.launch_builder(&self.scatter_rows);
        launch
            .arg(output.values_mut())
            .arg(positions.values())
            .arg(values.values())
            .arg(&n)
            .arg(&rows)
            .arg(&width);
        // SAFETY: checked dense row widths bound the reads. The kernel
        // checks the destination row and uses atomic stores so even malformed
        // duplicate positions cannot cause racing non-atomic writes.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (n.div_ceil(8).min(65535), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("scatter CUDA rows", &e))?;
        self.finish_graph_step()?;
        self.graph_kernel = Some("scatter_rows");
        Ok(())
    }

    #[cfg(not(te_rocm))]
    fn weight_bank(&mut self, bytes: usize) -> Result<GraphBuffer, TensorError> {
        if bytes == 0 || self.recording.is_some() {
            return Err(error(ErrorCode::InvalidBuffer, "invalid CUDA weight bank"));
        }
        self.flush_region()?;
        let mut bank = GraphBuffer::uninit(&self.stream, bytes)?;
        self.stream
            .memset_zeros(bank.values_mut())
            .map_err(|e| driver_error("initialize weight bank", &e))?;
        self.finish_graph_step()?;
        Ok(bank)
    }

    #[cfg(not(te_rocm))]
    fn write_blocks(
        &mut self,
        bank: &mut GraphBuffer,
        offset: usize,
        src: BufferView<'_>,
    ) -> Result<(), TensorError> {
        let bytes = src.as_slice::<i8>()?;
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA weight block write");
        let end = offset.checked_add(bytes.len()).ok_or_else(invalid)?;
        if !bank.is_on(self)
            || !bank.storage.writable()
            || bank.pending.is_some()
            || self.recording.is_some()
            || end > bank.byte_len()
        {
            return Err(invalid());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        self.flush_region()?;
        // SAFETY: this exclusive graph allocation covers the checked byte span.
        // values_mut also invalidates any derived packed representation.
        let mut target =
            unsafe { bank.values_mut().transmute_mut::<i8>(end) }.ok_or_else(invalid)?;
        self.stream
            .memcpy_htod(bytes, &mut target.slice_mut(offset..end))
            .map_err(|e| driver_error("upload weight blocks", &e))?;
        self.finish_graph_step()
    }

    fn resident_fusion(
        &self,
        graph: &tensor_engine_ir::ResolvedGraph<'_>,
        _rows: usize,
    ) -> Option<Box<dyn tensor_engine_runtime::Fusion<Self> + Send>> {
        self.recording.is_none().then(|| {
            Box::new(super::expression::Expressions::resident(graph))
                as Box<dyn tensor_engine_runtime::Fusion<Self> + Send>
        })
    }

    fn set_resident_pool_limit(&mut self, bytes: Option<usize>) {
        let pool = self.graph_pool.get_or_insert_with(Default::default);
        pool.set_limit(bytes);
        #[cfg(not(te_rocm))]
        if self.regions.is_some() {
            pool.prefer_stable_order();
        }
    }

    fn resident_pool_stats(&self) -> Option<tensor_engine_runtime::ResidentPoolStats> {
        self.graph_pool.as_ref().map(pool::Pool::stats)
    }

    #[cfg(not(te_rocm))]
    fn supports_resident_queue(&self) -> bool {
        // GraphBuffer binds every operand to this stream. Async allocation
        // orders frees and reuse after the last queued consumer, including
        // when the last Rust handle is dropped between submissions.
        self.recording.is_none() && self.stream.context().has_async_alloc()
    }

    fn supports_rank_one_scan(&self) -> bool {
        self.recording.is_none()
    }

    fn enqueue_scan(
        &mut self,
        shape: [usize; 4],
        inputs: &[&GraphBuffer],
        offsets: [usize; 6],
    ) -> Result<(GraphBuffer, GraphBuffer), TensorError> {
        self.encode_rank_one_scan(shape, inputs, Some(offsets))
    }

    fn enqueue_update(
        &mut self,
        target: &mut Arc<GraphBuffer>,
        patch: &GraphBuffer,
        update: tensor_engine_runtime::SliceUpdate,
        available: usize,
    ) -> Result<Option<GraphBuffer>, TensorError> {
        if self.recording.is_some()
            || !target.is_on(self)
            || !patch.is_on(self)
            || target.bytes != update.target_bytes()
            || patch.bytes != update.patch_bytes()
        {
            return Err(error(ErrorCode::InvalidBuffer, "invalid CUDA slice update"));
        }
        if patch.bytes == 0 {
            return Ok(None);
        }
        let unique =
            target.storage.writable() && target.pending.is_none() && Arc::get_mut(target).is_some();
        let [count, pitch, start, width, unit, inplace] = update.dispatch(unique, available)?;
        let mut replacement = if unique {
            None
        } else {
            Some(self.resident_buffer(target.bytes)?)
        };
        let (old, out) = match &mut replacement {
            Some(new) => (target.values(), new.values_mut()),
            None => (patch.values(), Arc::get_mut(target).unwrap().values_mut()),
        };
        let mut launch = self.stream.launch_builder(&self.strided.resident_update);
        launch
            .arg(old)
            .arg(patch.values())
            .arg(out)
            .arg(&count)
            .arg(&pitch)
            .arg(&start)
            .arg(&width)
            .arg(&unit)
            .arg(&inplace);
        // SAFETY: validated geometry and lengths. Only an exclusive, owned
        // allocation may be reused. Each lane writes a distinct location.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (count.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|e| driver_error("update resident slice", &e))?;
        Ok(replacement)
    }

    fn shares_resident_slice(&self, _source: &GraphBuffer, range: std::ops::Range<usize>) -> bool {
        !range.is_empty() && range.start.is_multiple_of(4) && range.len().is_multiple_of(4)
    }

    fn resident_slice(
        &mut self,
        source: &Arc<GraphBuffer>,
        range: std::ops::Range<usize>,
    ) -> Result<Option<tensor_engine_runtime::ResidentSlice<GraphBuffer>>, TensorError> {
        use tensor_engine_runtime::ResidentSlice;
        let invalid = || error(ErrorCode::InvalidBuffer, "invalid CUDA resident slice");
        if !source.is_on(self) || range.start > range.end || range.end > source.bytes {
            return Err(invalid());
        }
        let bytes = range.len();
        let (ptr, _read) = source.values().device_ptr(&self.stream);
        let address = ptr.checked_add(range.start as u64).ok_or_else(invalid)?;
        // SAFETY: the range is inside the initialized logical value. Keep
        // the original allocation alive across nested views. All accesses
        // are ordered on the same stream. Views cannot be write targets.
        if let Some(mut view) = unsafe { self.borrow_graph_buffer(address, bytes) } {
            view.storage = Storage::View(match &source.storage {
                Storage::View(root) => root.clone(),
                _ => source.clone(),
            });
            return Ok(Some(ResidentSlice::View(view)));
        }
        // A CudaSlice<f32> cannot represent a fragment of a word.
        let out = self.resident_buffer(bytes)?;
        if bytes != 0 {
            let (dst, _write) = out.values().device_ptr(&self.stream);
            // SAFETY: distinct allocations, checked range and exact byte
            // count. The graph stream orders this copy before consumption.
            unsafe {
                cudarc::driver::result::memcpy_dtod_async(
                    dst,
                    address,
                    bytes,
                    self.stream.cu_stream(),
                )
            }
            .map_err(|e| driver_error("copy resident slice", &e))?;
        }
        Ok(Some(ResidentSlice::Copy(out)))
    }

    fn workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        if scalar64(op).is_some() {
            return Some(0);
        }
        select(op)
            .map(|_| 0)
            .or_else(|| Call::select_with_float64(op).map(|call| call.workspace()))
    }

    fn converts_matrices(&self) -> bool {
        true
    }

    fn last_kernel(&self) -> Option<&'static str> {
        self.graph_kernel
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
        if inputs.iter().any(|b| !b.is_on(self))
            || previous
                .as_ref()
                .is_some_and(|b| !b.is_on(self) || b.pending.is_some() || !b.storage.writable())
        {
            return Err(invalid());
        }
        let (call, bytes) = tensor_engine_runtime::strided::Wide::panel(
            op,
            inputs.map(GraphBuffer::byte_len),
            previous.as_ref().map(GraphBuffer::byte_len),
        )
        .ok_or_else(invalid)?;
        let mut out = match previous {
            Some(b) => b,
            None => self.resident_buffer(bytes)?,
        };
        self.strided_into(call, op, &inputs, &mut out)?;
        self.finish_graph_step()?;
        Ok(out)
    }

    fn selected_workspace(&self, op: &DeviceOp<'_>) -> Option<usize> {
        GroupedRows::select(op)
            .map(|_| size_of::<u32>())
            .or_else(|| Call::select_with_float64(op).map(|call| call.workspace()))
    }

    fn accumulate_quantized(
        &mut self,
        op: &DeviceOp<'_>,
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        use tensor_engine_core::DType;
        let Some(Call::Bytes(call)) = Call::select_with_float64(op) else {
            return Ok(false);
        };
        if call.matrices != 0
            || self.recording.is_some()
            || matches!(out.storage, Storage::View(_))
            || out.pending.is_some()
        {
            return Ok(false);
        }
        let [a, b] = op.operands else {
            return Ok(false);
        };
        if a.descriptor.plain() != Some(DType::Float32)
            || op.output.plain() != Some(DType::Float32)
            || a.is_constant
            || a.descriptor.shape != [call.k as usize]
            || op.output.shape != [call.m as usize]
            || op.rows != call.rows as usize
            || op.rows == 0
            || [x, w, &*out].iter().any(|buf| !buf.is_on(self))
            || x.byte_len() != a.descriptor.byte_size(op.rows)?
            || w.byte_len() != b.descriptor.byte_size(1)?
            || out.byte_len() != op.output.byte_size(op.rows)?
        {
            return Err(error(ErrorCode::InvalidBuffer, "invalid quantized panel"));
        }
        self.byte_product(call, &[x, w], out, true)?;
        self.finish_graph_step()?;
        Ok(true)
    }

    fn accumulate_matmul(
        &mut self,
        (m, k, n): (usize, usize, usize),
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        self.accumulate_dense::<f32>((m, k, n), x, w, out)
    }

    fn accumulate_matmul_f64(
        &mut self,
        (m, k, n): (usize, usize, usize),
        x: &GraphBuffer,
        w: &GraphBuffer,
        out: &mut GraphBuffer,
    ) -> Result<bool, TensorError> {
        self.accumulate_dense::<f64>((m, k, n), x, w, out)
    }

    fn k_pinned_capacity(&self) -> [usize; 5] {
        self.tile_pipeline
            .as_ref()
            .map_or([0; 5], |p| p.capacities())
    }
    fn pipeline_contraction(
        &mut self,
        shape: [usize; 3],
        tile: [usize; 3],
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
    ) -> Result<Option<(usize, usize)>, TensorError> {
        if self.recording.is_some() || self.blas.is_none() {
            return Ok(None);
        }
        self.finish_graph_step()?;
        self.run_contraction(shape, tile, x, w, out)
    }

    fn pipeline_matmul(
        &mut self,
        plan: &tensor_engine_runtime::MatmulTiles,
        x: &[f32],
        w: &[f32],
        out: &mut [u8],
    ) -> Result<Option<usize>, TensorError> {
        if self.recording.is_some() {
            return Ok(None);
        }
        self.finish_graph_step()?;
        self.run_tiles(plan, x, w, out)
    }

    fn supports_binary_upload(&self, op: &DeviceOp<'_>) -> bool {
        self.recording.is_none() && binary_upload_code(op).is_some()
    }

    fn enqueue_binary_upload(
        &mut self,
        op: &DeviceOp<'_>,
        resident: &GraphBuffer,
        upload: BufferView<'_>,
        upload_first: bool,
    ) -> Result<GraphBuffer, TensorError> {
        let bytes = op.output.byte_size(1)?;
        if self.recording.is_some()
            || !resident.is_on(self)
            || resident.bytes < bytes
            || upload.byte_len() != bytes
        {
            return Err(error(ErrorCode::InvalidBuffer, "invalid binary upload"));
        }
        let code = binary_upload_code(op)
            .ok_or_else(|| error(ErrorCode::InvalidGraph, "unsupported binary upload"))?;
        let count = (bytes / 4) as u32;
        let first = u32::from(upload_first);
        let mut out = self.enqueue_input(upload)?;
        let mut launch = self.kernel_stream().launch_builder(&self.binary_upload);
        launch
            .arg(resident.values())
            .arg(out.values_mut())
            .arg(&count)
            .arg(&code)
            .arg(&first);
        let cfg = LaunchConfig {
            grid_dim: (count.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: both buffers cover the validated u32 element count.
        // Only the new allocation is written, once per in-range lane.
        unsafe { launch.launch(cfg) }.map_err(|e| driver_error("binary upload", &e))?;
        Ok(out)
    }

    fn upload(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        self.upload_panel(None, data)
    }

    fn upload_panel(
        &mut self,
        previous: Option<GraphBuffer>,
        data: BufferView<'_>,
    ) -> Result<GraphBuffer, TensorError> {
        // Transfers preserve the bit pattern. The selected kernel reads
        // UInt32 indices with __float_as_uint.
        let bytes = data.as_slice::<i8>()?;
        let mut buffer = match previous.filter(|b| {
            b.is_on(self) && b.bytes == bytes.len() && b.pending.is_none() && b.storage.writable()
        }) {
            Some(buffer) => buffer,
            None => self.resident_buffer(bytes.len())?,
        };
        buffer.packed = None;
        if !bytes.is_empty() {
            // SAFETY: the allocation has at least `bytes.len()` bytes.
            let mut target = unsafe { buffer.words.transmute_mut::<i8>(bytes.len()) }
                .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid CUDA buffer length"))?;
            self.stream
                .memcpy_htod(bytes, &mut target)
                .map_err(|e| driver_error("copy to the device", &e))?;
        }
        self.finish_graph_step()?;
        if self.bf16.is_some() && bytes.len() >= 32768 {
            buffer.packed = Some(Default::default());
        }
        Ok(buffer)
    }

    fn enqueue_input(&mut self, data: BufferView<'_>) -> Result<GraphBuffer, TensorError> {
        let bytes = data.as_slice::<i8>()?;
        if bytes.is_empty() || bytes.len() > MAX_QUEUED_INPUT {
            return self.upload(data);
        }
        if matches!(self.graph_upload, Upload::Unused) {
            // SAFETY: initialize the entire allocation before using any prefix.
            self.graph_upload = match unsafe {
                self.stream
                    .context()
                    .alloc_pinned_with_flags(MAX_QUEUED_INPUT, 0)
            } {
                Ok(mut host) => {
                    host.as_mut_slice()
                        .map_err(|e| driver_error("initialize graph input", &e))?
                        .fill(0);
                    Upload::Pinned { host, used: 0 }
                }
                Err(_) => Upload::Pageable,
            };
        }
        let Upload::Pinned { host, used } = &mut self.graph_upload else {
            return self.upload(data);
        };
        // Keep small varying inputs in disjoint ranges until completion.
        // The pinned allocation's own event does not track subslices.
        if bytes.len() > MAX_QUEUED_INPUT - *used {
            self.stream
                .synchronize()
                .map_err(|e| driver_error("wait for graph input", &e))?;
            *used = 0;
        }
        #[cfg(not(te_rocm))]
        let staged = {
            let ptr = host
                .as_mut_ptr()
                .map_err(|e| driver_error("stage graph input", &e))?;
            // SAFETY: only borrow the unused tail. Earlier DMA reads may
            // still use the prefix. Finish, wrap and device drop fence it.
            unsafe { std::slice::from_raw_parts_mut(ptr.add(*used), bytes.len()) }
        };
        #[cfg(te_rocm)]
        let staged = &mut host
            .as_mut_slice()
            .map_err(|e| driver_error("stage graph input", &e))?[..bytes.len()];
        staged.copy_from_slice(bytes);
        let mut buffer = Self::allocate_resident(
            &self.stream,
            self.graph_pool.as_ref(),
            self.recording.is_some(),
            bytes.len(),
        )?;
        // SAFETY: GraphBuffer rounds up to a whole number of words.
        let mut dst = unsafe { buffer.words.transmute_mut::<i8>(bytes.len()) }
            .ok_or_else(|| error(ErrorCode::InvalidBuffer, "invalid CUDA buffer length"))?;
        #[cfg(te_rocm)]
        let sent = {
            *used = MAX_QUEUED_INPUT;
            // SAFETY: fence the entire slot before reuse and in Device::drop.
            unsafe { self.stream.enqueue_staged(staged, &mut dst) }
        };
        #[cfg(not(te_rocm))]
        let sent = {
            *used += bytes.len();
            self.stream.memcpy_htod(staged, &mut dst)
        };
        sent.map_err(|e| driver_error("queue graph input", &e))?;
        if self.bf16.is_some() && bytes.len() >= 32768 {
            buffer.packed = Some(Default::default());
        }
        Ok(buffer)
    }

    fn prefetch_input(
        &mut self,
        data: BufferView<'_>,
        limit: usize,
    ) -> Result<Option<GraphBuffer>, TensorError> {
        if self.recording.is_some() {
            return Ok(None);
        }
        self.graph_inputs
            .submit(&self.stream, data.as_slice::<i8>()?, limit)
    }

    fn prefetch(&mut self, buffer: &mut GraphBuffer, limit: usize) -> Result<bool, TensorError> {
        // Status-producing kernels require a checked stream drain.
        if self.check_status || !buffer.is_on(self) || matches!(buffer.storage, Storage::Borrowed) {
            return Ok(false);
        }
        self.graph_prefetch.submit(buffer, limit)
    }

    fn download_output(
        &mut self,
        buffer: &GraphBuffer,
        data: &mut tensor_engine_core::MutableBufferView<'_>,
    ) -> Result<(), TensorError> {
        self.download(buffer, data.overwrite_bytes()?)
    }

    fn download(&mut self, buffer: &GraphBuffer, data: &mut [u8]) -> Result<(), TensorError> {
        if !buffer.is_on(self) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "invalid CUDA graph download",
            ));
        }
        if let Some(slot) = &buffer.pending {
            if data.len() != buffer.bytes {
                return Err(error(ErrorCode::InvalidBuffer, "invalid prefetched length"));
            }
            let ready = slot
                .as_slice()
                .map_err(|e| driver_error("wait for prefetch", &e))?;
            data.copy_from_slice(&ready[..data.len()]);
            return self.check_graph_status();
        }
        // A small pageable read behind queued kernels can spend longer
        // waiting in the copy API than draining the stream first.
        if data.len() < MIN_READBACK {
            self.finish_graph_step()?;
        }
        self.graph_readback.read(buffer, data)?;
        self.graph_upload.completed();
        self.check_graph_status()
    }

    fn compute(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let buffer = self.enqueue(op, inputs)?;
        self.finish_graph_step()?;
        Ok(buffer)
    }

    fn finish(&mut self) -> Result<(), TensorError> {
        self.finish_graph_step()
    }

    fn enqueue(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        if inputs.iter().any(|b| !b.is_on(self)) {
            return Err(error(
                ErrorCode::InvalidBuffer,
                "graph buffer belongs to a different stream",
            ));
        }
        self.graph_kernel = None;
        if let Some(value) = scalar64(op) {
            return self.enqueue_input(BufferView::from_slice(&[value]));
        }
        if op.operands.len() == 3 && GroupedRows::select(op).is_some() {
            return self.selected_product(op, inputs);
        }
        if select(op).is_none() {
            return self.strided(op, inputs);
        }
        let kernel = Kernel::bind(op, inputs.iter().map(|b| b.bytes))?;
        if let Kernel::Scalar(value) = kernel {
            return self.enqueue_input(BufferView::from_slice(&[value]));
        }
        let count = (op.output.byte_size(op.rows)? / 4) as u32;
        let mut out = self.graph_output(op)?;
        self.dense_into(kernel, inputs, count, out.values_mut())?;
        Ok(out)
    }
}

impl Device {
    fn selected_product(
        &mut self,
        op: &DeviceOp<'_>,
        inputs: &[&GraphBuffer],
    ) -> Result<GraphBuffer, TensorError> {
        let dims = GroupedRows::select(op)
            .ok_or_else(|| error(ErrorCode::InvalidGraph, "unsupported selected product"))?;
        if inputs.len() != 3 {
            return Err(error(
                ErrorCode::InputMismatch,
                "expected three selected product operands",
            ));
        }
        for (buffer, operand) in inputs.iter().zip(op.operands) {
            if buffer.bytes < operand.descriptor.byte_size(1)? {
                return Err(error(
                    ErrorCode::InvalidBuffer,
                    "short selected product operand",
                ));
            }
        }
        let mut out = self.graph_output(op)?;
        let grouped = self.grouped_rows_enabled && dims.prefer_grouped();
        let tiles = dims.n.div_ceil(32);
        let (kernel, grid_dim, block_dim) = if grouped {
            // A vector tile reuses each activation across four output columns.
            // Views and external bindings can start at a non-vector offset
            // even when the descriptor has zero offset. Check both addresses.
            if cfg!(not(te_rocm))
                && dims.n >= 64
                && dims.n.is_multiple_of(4)
                && inputs[1]
                    .values()
                    .device_ptr(&self.stream)
                    .0
                    .is_multiple_of(16)
                && out.values().device_ptr(&self.stream).0.is_multiple_of(16)
            {
                (
                    &self.grouped_rows,
                    (dims.n.div_ceil(64), dims.pairs, 1),
                    (128, 1, 1),
                )
            } else {
                (&self.grouped_rows, (tiles, dims.pairs, 1), (256, 1, 1))
            }
        } else {
            self.stream
                .memset_zeros(out.values_mut())
                .map_err(|e| driver_error("zero selected product", &e))?;
            (&self.selected_f32, (tiles, dims.pairs, 1), (32, 8, 1))
        };
        self.check_status = true;
        let cfg = LaunchConfig {
            grid_dim,
            block_dim,
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(kernel);
        launch
            .arg(inputs[0].values())
            .arg(inputs[1].values())
            .arg(inputs[2].values())
            .arg(out.values_mut())
            .arg(&mut self.status)
            .arg(&dims.matrices)
            .arg(&dims.choices)
            .arg(&dims.k)
            .arg(&dims.n)
            .arg(&dims.broadcast);
        if grouped {
            launch.arg(&dims.pairs);
        }
        // SAFETY: verified stream, descriptors and byte lengths. Both kernels
        // bounds-check IDs and write disjoint output tiles on the graph stream.
        unsafe { launch.launch(cfg) }.map_err(|e| driver_error("launch selected product", &e))?;
        if grouped {
            self.grouped_row_dispatches += 1;
            self.graph_kernel = Some("GroupedRows");
        }
        Ok(out)
    }
}

impl Device {
    pub(crate) fn kernel_stream(&self) -> &Arc<CudaStream> {
        self.recording.as_ref().unwrap_or(&self.stream)
    }

    pub(super) fn replay(&self, graph: &CudaGraph) -> Result<(), TensorError> {
        let stream = &self.stream;
        stream
            .context()
            .bind_to_thread()
            .map_err(|e| driver_error("bind CUDA graph", &e))?;
        // SAFETY: the captured executable and launch stream share a primary
        // context. The caller holds all buffers and the device exclusively
        // through submission. Other streams wait for the producer before reading its output.
        unsafe { cudarc::driver::result::graph::launch(graph.cu_graph_exec(), stream.cu_stream()) }
            .map_err(|e| driver_error("launch CUDA graph", &e))?;
        Ok(())
    }

    pub(super) fn recorder(&mut self, dense: bool) -> Result<Recorder<'_>, TensorError> {
        // Capture on an isolated stream so legacy default streams also work.
        // No work executes there. Replays use the original compute stream.
        let context = CudaContext::new(self.stream.context().ordinal())
            .map_err(|e| driver_error("open capture context", &e))?;
        if context.cu_ctx() != self.stream.context().cu_ctx() {
            return Err(error(ErrorCode::InvalidBuffer, "capture context mismatch"));
        }
        // SAFETY: this private wrapper only records work, never runs it.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|e| driver_error("create capture stream", &e))?;
        let blas = if dense {
            super::product::open_blas(&stream)
        } else {
            None
        };
        Ok(Recorder {
            device: self,
            stream,
            blas,
        })
    }
}

/// Reuse one isolated stream and cuBLAS handle for a series of captures.
/// Bind the device exclusively so no other work can use this recorder.
pub(super) struct Recorder<'a> {
    device: &'a mut Device,
    stream: Arc<CudaStream>,
    blas: Option<cudarc::cublas::CudaBlas>,
}

impl Recorder<'_> {
    pub(super) fn capture(
        &mut self,
        record: impl FnOnce(&mut Device) -> Result<(), TensorError>,
    ) -> Result<CudaGraph, TensorError> {
        let stream = self.stream.clone();
        capture_stream(&stream, || self.submit(record))
    }

    pub(super) fn stream(&self) -> Arc<CudaStream> {
        self.stream.clone()
    }

    pub(super) fn submit(
        &mut self,
        record: impl FnOnce(&mut Device) -> Result<(), TensorError>,
    ) -> Result<(), TensorError> {
        self.device.recording = Some(self.stream.clone());
        std::mem::swap(&mut self.device.blas, &mut self.blas);
        let recorded = record(self.device);
        std::mem::swap(&mut self.device.blas, &mut self.blas);
        self.device.recording = None;
        recorded
    }
}

impl Device {
    pub(super) fn dense_into(
        &mut self,
        kernel: Kernel,
        inputs: &[&GraphBuffer],
        count: u32,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), TensorError> {
        match kernel {
            Kernel::MatMul {
                rows,
                n,
                m,
                lhs_period,
            } => {
                if (lhs_period == 0 || lhs_period >= rows)
                    && self.packed_product(
                        inputs[0],
                        inputs[1],
                        out,
                        [rows, n, m],
                        [0, 0],
                        false,
                    )?
                {
                    self.graph_kernel = Some(if rows < 32 { "NarrowGEMV" } else { "BF16" });
                    return Ok(());
                }
                self.graph_kernel = Some(self.product(
                    &inputs[0].words,
                    &inputs[1].words,
                    out,
                    super::product::Shape {
                        rows,
                        k: n,
                        n: m,
                        period: lhs_period,
                    },
                )?);
            }
            Kernel::Elementwise {
                op,
                width,
                lhs,
                rhs,
            } => {
                let code = op as u32;
                let cfg = LaunchConfig {
                    grid_dim: (count.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let b = inputs.get(1).copied().unwrap_or(inputs[0]);
                let mut launch = self.kernel_stream().launch_builder(&self.elementwise);
                launch
                    .arg(inputs[0].values())
                    .arg(b.values())
                    .arg(out)
                    .arg(&count)
                    .arg(&code)
                    .arg(&width)
                    .arg(&lhs.width)
                    .arg(&lhs.stride)
                    .arg(&rhs.width)
                    .arg(&rhs.stride);
                // SAFETY: bind checked the sizes and nonzero widths. Each
                // in-range thread writes one element of a fresh allocation.
                unsafe { launch.launch(cfg) }
                    .map_err(|e| driver_error("launch graph operation", &e))?;
            }
            Kernel::Scalar(_) => unreachable!(),
        }
        Ok(())
    }
}

/// Record a sequence of generic and custom kernel submissions on a private stream.
pub(super) fn capture_stream(
    stream: &Arc<CudaStream>,
    record: impl FnOnce() -> Result<(), TensorError>,
) -> Result<CudaGraph, TensorError> {
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(|e| driver_error("begin CUDA capture", &e))?;
    let recorded = record();
    // Always end capture, even if a kernel submission failed.
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
    recorded?;
    graph
        .map_err(|e| driver_error("instantiate CUDA graph", &e))?
        .ok_or_else(|| error(ErrorCode::Internal, "empty CUDA graph"))
}
