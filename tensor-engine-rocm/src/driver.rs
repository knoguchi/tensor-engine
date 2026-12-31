//! HIP implementation of the driver interfaces used by the common GPU code.
//! Device addresses are represented as u64 to match the kernel parameter ABI.
use crate::ffi::{self, Ptr, api};
use std::{
    ffi::CString,
    marker::PhantomData,
    ptr::null_mut,
    sync::{Arc, Mutex},
};

pub use CudaContext as HipContext;
pub use CudaFunction as HipFunction;
pub use CudaSlice as HipSlice;
pub use CudaStream as HipStream;

pub type DriverError = tensor_engine_core::TensorError;
type Result<T> = std::result::Result<T, DriverError>;
fn invalid() -> DriverError {
    DriverError::new(
        tensor_engine_core::ErrorCode::InvalidBuffer,
        "invalid HIP buffer or dimensions",
    )
}
pub(crate) fn check(name: &str, status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let code = if status == 2 && name.starts_with("hip") {
        tensor_engine_core::ErrorCode::ResourceExhausted
    } else {
        tensor_engine_core::ErrorCode::Internal
    };
    Err(DriverError::new(code, format!("{name} returned {status}")))
}

// Keep all HIP function pointer invocations inside explicitly unsafe blocks.
macro_rules! hip {
    ($name:ident($($arg:expr),* $(,)?)) => {
        check(stringify!($name), (api()?.$name)($($arg),*))
    };
}
#[allow(non_camel_case_types, non_snake_case)]
pub mod sys {
    pub type CUdeviceptr = u64;
    pub type CUstream = *mut std::ffi::c_void;
    pub enum CUstreamCaptureMode {
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    }
    pub struct CUgraphInstantiate_flags(pub u64);
}

pub(crate) mod result {
    use super::*;
    pub mod ctx {
        use super::*;
        pub unsafe fn set_current(id: i32) -> Result<()> {
            // SAFETY: HIP checks the ordinal.
            unsafe { hip!(hipSetDevice(id)) }
        }
    }
    pub mod graph {
        use super::*;
        pub unsafe fn launch(exec: Ptr, stream: Ptr) -> Result<()> {
            // SAFETY: caller retains the executable, stream and its operands.
            unsafe { hip!(hipGraphLaunch(exec, stream)) }
        }
    }
    pub unsafe fn memcpy_dtod_async(dst: u64, src: u64, n: usize, s: Ptr) -> Result<()> {
        // SAFETY: caller guarantees both ranges live through completion.
        unsafe {
            hip!(hipMemcpyAsync(
                dst as Ptr,
                src as Ptr,
                n,
                ffi::DEVICE_TO_DEVICE,
                s
            ))
        }
    }
    pub unsafe fn memcpy_htod_async<T>(dst: u64, src: &[T], s: Ptr) -> Result<()> {
        // SAFETY: caller allocated dst for the descriptors. Fence the host
        // borrow since the descriptor vector is dropped after submission.
        unsafe {
            hip!(hipMemcpyAsync(
                dst as Ptr,
                src.as_ptr().cast(),
                size_of_val(src),
                ffi::HOST_TO_DEVICE,
                s
            ))?;
            hip!(hipStreamSynchronize(s))
        }
    }
    pub unsafe fn memset_d8_async(dst: u64, value: u8, n: usize, s: Ptr) -> Result<()> {
        // SAFETY: caller guarantees the writable range and stream.
        unsafe { hip!(hipMemsetAsync(dst as Ptr, value.into(), n, s)) }
    }
}

pub struct CudaContext {
    id: i32,
    pending: Mutex<Option<DriverError>>,
}
impl CudaContext {
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        let ctx = Arc::new(Self {
            id: ordinal.try_into().map_err(|_| invalid())?,
            pending: Mutex::default(),
        });
        ctx.bind_to_thread()?;
        Ok(ctx)
    }
    pub fn ordinal(&self) -> usize {
        self.id as usize
    }
    pub(crate) fn cu_ctx(&self) -> i32 {
        self.id
    }
    fn bind(&self) -> Result<()> {
        // SAFETY: HIP checks this thread's device selection.
        unsafe { result::ctx::set_current(self.id) }
    }
    pub fn bind_to_thread(&self) -> Result<()> {
        self.bind()?;
        if let Some(err) = self.pending.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }
    pub(crate) fn record_err(&self, r: Result<()>) {
        if let Err(err) = r {
            *self.pending.lock().unwrap() = Some(err)
        }
    }
    pub fn synchronize(&self) -> Result<()> {
        self.bind_to_thread()?;
        // SAFETY: device selected above.
        unsafe { hip!(hipDeviceSynchronize()) }
    }
    pub fn default_stream(self: &Arc<Self>) -> Arc<CudaStream> {
        Arc::new(CudaStream {
            ctx: self.clone(),
            raw: null_mut(),
            owned: false,
        })
    }
    pub fn new_stream(self: &Arc<Self>) -> Result<Arc<CudaStream>> {
        self.bind_to_thread()?;
        let mut raw = null_mut();
        // SAFETY: output is a writable stream slot. Nonblocking stream.
        unsafe { hip!(hipStreamCreateWithFlags(&mut raw, 1))? };
        Ok(Arc::new(CudaStream {
            ctx: self.clone(),
            raw,
            owned: true,
        }))
    }
    pub(crate) unsafe fn wrap_borrowed_stream(self: &Arc<Self>, raw: Ptr) -> Arc<CudaStream> {
        Arc::new(CudaStream {
            ctx: self.clone(),
            raw,
            owned: false,
        })
    }
    // Dependencies are explicit via join(), including during capture.
    pub(crate) fn is_managing_stream_synchronization(&self) -> bool {
        false
    }
    /// Explicit stream joins are always used by the HIP driver.
    /// # Safety
    /// The caller must order conflicting accesses across streams.
    pub unsafe fn disable_event_tracking(&self) {}
    pub(crate) fn new_event(self: &Arc<Self>, _: Option<()>) -> Result<CudaEvent> {
        self.bind_to_thread()?;
        let mut raw = null_mut();
        // SAFETY: writable event slot. Timing is disabled.
        unsafe { hip!(hipEventCreateWithFlags(&mut raw, 2))? };
        Ok(CudaEvent {
            ctx: self.clone(),
            raw,
        })
    }
    pub(crate) fn load_module(
        self: &Arc<Self>,
        image: crate::nvrtc::Ptx,
    ) -> Result<Arc<CudaModule>> {
        self.bind_to_thread()?;
        if image.0.is_empty() {
            return Err(invalid());
        }
        let mut raw = null_mut();
        // SAFETY: embedded hipcc code object with static lifetime.
        unsafe { hip!(hipModuleLoadData(&mut raw, image.0.as_ptr().cast()))? };
        Ok(Arc::new(CudaModule {
            ctx: self.clone(),
            raw,
        }))
    }
}

pub struct CudaStream {
    ctx: Arc<CudaContext>,
    raw: Ptr,
    owned: bool,
}
pub struct CudaEvent {
    ctx: Arc<CudaContext>,
    raw: Ptr,
}
pub struct CudaModule {
    ctx: Arc<CudaContext>,
    raw: Ptr,
}
pub struct CudaGraph {
    stream: Arc<CudaStream>,
    ctx: Arc<CudaContext>,
    raw: Ptr,
}
#[derive(Clone)]
pub struct CudaFunction {
    module: Arc<CudaModule>,
    raw: Ptr,
}

macro_rules! shared_handle {
    ($($ty:ty),*) => {$(
        // SAFETY: HIP handles can move between threads after binding the device.
        unsafe impl Send for $ty {}
        // SAFETY: shared operations use thread-safe HIP APIs and immutable handles.
        unsafe impl Sync for $ty {}
    )*};
}
shared_handle!(CudaStream, CudaEvent, CudaModule, CudaFunction);

macro_rules! release {
    ($ty:ty,$destroy:ident) => {
        impl Drop for $ty {
            fn drop(&mut self) {
                let res = self.ctx.bind().and_then(|_| {
                    // SAFETY: last owner of a handle on its original device.
                    unsafe { hip!($destroy(self.raw)) }
                });
                self.ctx.record_err(res);
            }
        }
    };
}
release!(CudaEvent, hipEventDestroy);
release!(CudaModule, hipModuleUnload);
release!(CudaGraph, hipGraphExecDestroy);
impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.owned {
            let res = self.ctx.bind().and_then(|_| {
                // SAFETY: final owner of a stream created by new_stream.
                unsafe { hip!(hipStreamDestroy(self.raw)) }
            });
            self.ctx.record_err(res);
        }
    }
}
impl CudaModule {
    pub(crate) fn load_function(self: &Arc<Self>, name: &str) -> Result<CudaFunction> {
        let name = CString::new(name).map_err(|_| invalid())?;
        let mut raw = null_mut();
        self.ctx.bind_to_thread()?;
        // SAFETY: valid module and terminated name. Function retains module.
        unsafe {
            hip!(hipModuleGetFunction(
                &mut raw,
                self.raw,
                name.as_ptr().cast()
            ))?
        };
        Ok(CudaFunction {
            module: self.clone(),
            raw,
        })
    }
}
impl CudaGraph {
    pub(crate) fn cu_graph_exec(&self) -> Ptr {
        self.raw
    }
}
impl CudaEvent {
    pub(crate) fn record(&self, s: &CudaStream) -> Result<()> {
        self.ctx.bind_to_thread()?;
        // SAFETY: event and stream are both live.
        unsafe { hip!(hipEventRecord(self.raw, s.raw)) }
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: the event is live.
        unsafe { hip!(hipEventSynchronize(self.raw)) }
    }
}
impl CudaStream {
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
    pub fn cu_stream(&self) -> Ptr {
        self.raw
    }
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind()?;
        // SAFETY: stream is live and current on this thread.
        unsafe { hip!(hipStreamSynchronize(self.raw)) }
    }
    pub fn join(&self, other: &Self) -> Result<()> {
        let event = other.ctx.new_event(None)?;
        event.record(other)?;
        self.ctx.bind_to_thread()?;
        // SAFETY: HIP retains the pending event after the host releases it.
        unsafe { hip!(hipStreamWaitEvent(self.raw, event.raw, 0)) }
    }
    pub(crate) fn begin_capture(&self, _: sys::CUstreamCaptureMode) -> Result<()> {
        self.ctx.bind_to_thread()?;
        // SAFETY: caller uses a private non-default stream, thread-local capture.
        unsafe { hip!(hipStreamBeginCapture(self.raw, 1)) }
    }
    pub(crate) fn end_capture(
        self: &Arc<Self>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>> {
        let mut graph = null_mut();
        let mut raw = null_mut();
        // SAFETY: matches begin_capture. The source graph is released even
        // when instantiation fails. The executable has independent ownership.
        unsafe {
            hip!(hipStreamEndCapture(self.raw, &mut graph))?;
            if graph.is_null() {
                return Ok(None);
            }
            let status = hip!(hipGraphInstantiateWithFlags(&mut raw, graph, flags.0));
            self.ctx.record_err(hip!(hipGraphDestroy(graph)));
            status?;
        }
        Ok(Some(CudaGraph {
            stream: self.clone(),
            ctx: self.ctx.clone(),
            raw,
        }))
    }
}

/// # Safety
/// Must have the same ABI as the corresponding HIP kernel parameter.
pub unsafe trait DeviceRepr {}
/// # Safety
/// Every bit pattern, including zero, must be valid. The type must have
/// no padding, since transfers copy the entire representation.
pub unsafe trait ValidAsZeroBits: DeviceRepr + Copy {}
macro_rules! scalar {
    ($($ty:ty),*) => {$(
        // SAFETY: native fixed-width HIP scalars.
        unsafe impl DeviceRepr for $ty {}
        // SAFETY: integer and IEEE floating zero are all-zero bytes.
        unsafe impl ValidAsZeroBits for $ty {}
    )*}
}
scalar!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

pub struct CudaSlice<T> {
    stream: Arc<CudaStream>,
    addr: u64,
    len: usize,
    marker: PhantomData<T>,
}
pub struct CudaView<'a, T> {
    stream: &'a Arc<CudaStream>,
    addr: u64,
    len: usize,
    marker: PhantomData<&'a T>,
}
pub struct CudaViewMut<'a, T> {
    stream: &'a Arc<CudaStream>,
    addr: u64,
    len: usize,
    marker: PhantomData<&'a mut T>,
}

impl<T> Drop for CudaSlice<T> {
    fn drop(&mut self) {
        if self.addr != 0 {
            let ctx = self.stream.context();
            let r = ctx.bind().and_then(|_| {
                // SAFETY: unique allocation owner. hipFree waits for pending use.
                unsafe { hip!(hipFree(self.addr as Ptr)) }
            });
            ctx.record_err(r);
        }
    }
}
mod sealed {
    pub trait Buffer {}
    pub trait Host {}
}
pub trait DeviceSlice<T>: sealed::Buffer {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn stream(&self) -> &Arc<CudaStream>;
    fn address(&self) -> u64;
}
pub trait DevicePtr<T>: DeviceSlice<T> {
    fn device_ptr(&self, _: &CudaStream) -> (u64, ()) {
        (self.address(), ())
    }
}
pub trait DevicePtrMut<T>: DevicePtr<T> {
    fn device_ptr_mut(&mut self, _: &CudaStream) -> (u64, ()) {
        (self.address(), ())
    }
}
macro_rules! buffer {
    ($ty:ty,$s:expr) => {
        impl<T> sealed::Buffer for $ty {}
        impl<T> DeviceSlice<T> for $ty {
            fn len(&self) -> usize {
                self.len
            }
            fn stream(&self) -> &Arc<CudaStream> {
                ($s)(&self.stream)
            }
            fn address(&self) -> u64 {
                self.addr
            }
        }
        impl<T> DevicePtr<T> for $ty {}
    };
}
buffer!(CudaSlice<T>, std::convert::identity);
buffer!(CudaView<'_, T>, std::ops::Deref::deref);
buffer!(CudaViewMut<'_, T>, std::ops::Deref::deref);
impl<T> DevicePtrMut<T> for CudaSlice<T> {}
impl<T> DevicePtrMut<T> for CudaViewMut<'_, T> {}

impl<T> CudaSlice<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
    pub(crate) fn leak(mut self) -> u64 {
        std::mem::take(&mut self.addr)
    }
    pub(crate) fn slice(&self, range: std::ops::RangeTo<usize>) -> CudaView<'_, T> {
        assert!(range.end <= self.len);
        CudaView {
            stream: &self.stream,
            addr: self.addr,
            len: range.end,
            marker: PhantomData,
        }
    }
    pub(crate) fn slice_mut(&mut self, range: std::ops::RangeTo<usize>) -> CudaViewMut<'_, T> {
        assert!(range.end <= self.len);
        CudaViewMut {
            stream: &self.stream,
            addr: self.addr,
            len: range.end,
            marker: PhantomData,
        }
    }
    pub(crate) unsafe fn transmute<U>(&self, len: usize) -> Option<CudaView<'_, U>> {
        (len.checked_mul(size_of::<U>())? <= self.len * size_of::<T>()).then_some(CudaView {
            stream: &self.stream,
            addr: self.addr,
            len,
            marker: PhantomData,
        })
    }
    pub(crate) unsafe fn transmute_mut<U>(&mut self, len: usize) -> Option<CudaViewMut<'_, U>> {
        (len.checked_mul(size_of::<U>())? <= self.len * size_of::<T>()).then_some(CudaViewMut {
            stream: &self.stream,
            addr: self.addr,
            len,
            marker: PhantomData,
        })
    }
}
impl<T> CudaView<'_, T> {
    pub(crate) fn slice(&self, range: std::ops::Range<usize>) -> CudaView<'_, T> {
        assert!(range.start <= range.end && range.end <= self.len);
        CudaView {
            stream: self.stream,
            addr: self.addr + (range.start * size_of::<T>()) as u64,
            len: range.len(),
            marker: PhantomData,
        }
    }
}

pub struct PinnedHostSlice<T> {
    ctx: Arc<CudaContext>,
    ptr: *mut T,
    len: usize,
    done: Option<CudaEvent>,
}
// SAFETY: owned pinned memory can be moved. Access waits for the copy event.
unsafe impl<T: Send> Send for PinnedHostSlice<T> {}
// SAFETY: immutable access waits on completion. Submissions need exclusive access.
unsafe impl<T: Sync> Sync for PinnedHostSlice<T> {}
impl<T> PinnedHostSlice<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn as_slice(&self) -> Result<&[T]> {
        if let Some(done) = &self.done {
            done.synchronize()?
        }
        // SAFETY: initialized allocation, transfer finished, immutable borrow.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, self.len) })
    }
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        if let Some(done) = &self.done {
            done.synchronize()?
        }
        // SAFETY: initialized allocation, transfer finished, exclusive borrow.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
    }
}
impl<T> Drop for PinnedHostSlice<T> {
    fn drop(&mut self) {
        let res = self.ctx.bind().and_then(|_| {
            if let Some(done) = &self.done {
                done.synchronize()?
            }
            // SAFETY: unique owner, no outstanding transfer.
            unsafe { hip!(hipHostFree(self.ptr.cast())) }
        });
        self.ctx.record_err(res);
    }
}
impl CudaContext {
    pub(crate) unsafe fn alloc_pinned<T: ValidAsZeroBits>(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<PinnedHostSlice<T>> {
        // SAFETY: use default flags for a zero-initialized pinned allocation.
        unsafe { self.alloc_pinned_with_flags(len, 0) }
    }
    pub(crate) unsafe fn alloc_pinned_with_flags<T: ValidAsZeroBits>(
        self: &Arc<Self>,
        len: usize,
        flags: u32,
    ) -> Result<PinnedHostSlice<T>> {
        self.bind_to_thread()?;
        let bytes = std::alloc::Layout::array::<T>(len)
            .map_err(|_| invalid())?
            .size();
        let mut raw = null_mut();
        // SAFETY: checked allocation size, HIP provides aligned host memory.
        unsafe {
            hip!(hipHostMalloc(&mut raw, bytes.max(1), flags))?;
            raw.write_bytes(0, bytes);
        }
        Ok(PinnedHostSlice {
            ctx: self.clone(),
            ptr: raw.cast(),
            len,
            done: None,
        })
    }
}

impl<T> sealed::Host for [T] {}
impl<T> sealed::Host for Vec<T> {}
impl<T> sealed::Host for PinnedHostSlice<T> {}
pub trait Destination<T>: sealed::Host {
    fn target(&mut self) -> Result<&mut [T]>;
    fn complete(&mut self, s: &CudaStream) -> Result<()> {
        s.synchronize()
    }
}
impl<T> Destination<T> for [T] {
    fn target(&mut self) -> Result<&mut [T]> {
        Ok(self)
    }
}
impl<T> Destination<T> for Vec<T> {
    fn target(&mut self) -> Result<&mut [T]> {
        Ok(self)
    }
}
impl<T> Destination<T> for PinnedHostSlice<T> {
    fn target(&mut self) -> Result<&mut [T]> {
        self.as_mut_slice()
    }
    fn complete(&mut self, s: &CudaStream) -> Result<()> {
        let r = s.ctx.new_event(None).and_then(|e| {
            e.record(s)?;
            self.done = Some(e);
            Ok(())
        });
        if r.is_err() {
            s.synchronize()?
        }
        r
    }
}

impl CudaStream {
    pub(crate) unsafe fn upgrade_device_ptr<T>(
        self: &Arc<Self>,
        addr: u64,
        len: usize,
    ) -> CudaSlice<T> {
        CudaSlice {
            stream: self.clone(),
            addr,
            len,
            marker: PhantomData,
        }
    }
    pub(crate) unsafe fn alloc<T>(self: &Arc<Self>, len: usize) -> Result<CudaSlice<T>> {
        self.ctx.bind_to_thread()?;
        let bytes = len.checked_mul(size_of::<T>()).ok_or_else(invalid)?;
        let mut raw = null_mut();
        // SAFETY: allocate the full checked range, retaining a pointer for
        // empty operands too. Ownership passes directly to the returned slice.
        unsafe {
            hip!(hipMalloc(&mut raw, bytes.max(1)))?;
            Ok(self.upgrade_device_ptr(raw as u64, len))
        }
    }
    pub fn alloc_zeros<T: ValidAsZeroBits>(self: &Arc<Self>, len: usize) -> Result<CudaSlice<T>> {
        // SAFETY: initialized on the same stream before first use.
        let mut buffer = unsafe { self.alloc(len)? };
        self.memset_zeros(&mut buffer)?;
        Ok(buffer)
    }
    pub fn memset_zeros<T: ValidAsZeroBits>(&self, dst: &mut impl DevicePtrMut<T>) -> Result<()> {
        self.ctx.bind_to_thread()?;
        // SAFETY: writable allocation, all-zero value is valid.
        unsafe {
            hip!(hipMemsetAsync(
                dst.address() as Ptr,
                0,
                dst.len() * size_of::<T>(),
                self.raw
            ))
        }
    }
    pub fn clone_htod<T: ValidAsZeroBits>(self: &Arc<Self>, src: &[T]) -> Result<CudaSlice<T>> {
        // SAFETY: copy initializes the entire allocation.
        let mut dst = unsafe { self.alloc(src.len())? };
        self.memcpy_htod(src, &mut dst)?;
        Ok(dst)
    }
    pub fn memcpy_htod<T: ValidAsZeroBits>(
        &self,
        src: &[T],
        dst: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        if src.len() > dst.len() || dst.stream().ctx.id != self.ctx.id {
            return Err(invalid());
        }
        self.ctx.bind_to_thread()?;
        // SAFETY: capacity checked above. Fence before releasing the host borrow.
        unsafe { result::memcpy_htod_async(dst.address(), src, self.raw) }
    }
    /// The owner must keep this pinned region immutable and alive until
    /// the stream is synchronized, including after later submission errors.
    pub(crate) unsafe fn enqueue_staged<T: ValidAsZeroBits>(
        &self,
        src: &[T],
        dst: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        if src.len() > dst.len() || dst.stream().ctx.id != self.ctx.id {
            return Err(invalid());
        }
        self.ctx.bind_to_thread()?;
        // SAFETY: the caller owns and fences the pinned input; the destination
        // allocation covers the transfer and hipFree fences outstanding use.
        unsafe {
            hip!(hipMemcpyAsync(
                dst.address() as Ptr,
                src.as_ptr().cast(),
                size_of_val(src),
                ffi::HOST_TO_DEVICE,
                self.raw
            ))
        }
    }
    pub fn clone_dtoh<T: ValidAsZeroBits>(&self, src: &impl DevicePtr<T>) -> Result<Vec<T>> {
        // SAFETY: all-zero representation is valid.
        let mut dst = vec![unsafe { std::mem::zeroed::<T>() }; src.len()];
        self.memcpy_dtoh(src, &mut dst)?;
        Ok(dst)
    }
    pub fn memcpy_dtoh<T: ValidAsZeroBits>(
        &self,
        src: &impl DevicePtr<T>,
        dst: &mut (impl Destination<T> + ?Sized),
    ) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let host = dst.target()?;
        if src.len() > host.len() || src.stream().ctx.id != self.ctx.id {
            return Err(invalid());
        }
        // SAFETY: destination covers the copy. A pinned destination retains
        // its event, while a borrowed slice is synchronized immediately.
        unsafe {
            hip!(hipMemcpyAsync(
                host.as_mut_ptr().cast(),
                src.address() as Ptr,
                src.len() * size_of::<T>(),
                ffi::DEVICE_TO_HOST,
                self.raw
            ))?
        };
        dst.complete(self)
    }
    pub fn memcpy_dtod<T: ValidAsZeroBits>(
        &self,
        src: &impl DevicePtr<T>,
        dst: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        if src.len() > dst.len()
            || dst.stream().ctx.id != self.ctx.id
            || src.stream().ctx.id != self.ctx.id
        {
            return Err(invalid());
        }
        self.ctx.bind_to_thread()?;
        // SAFETY: checked lengths, sealed buffer types and unique destination.
        unsafe {
            result::memcpy_dtod_async(
                dst.address(),
                src.address(),
                src.len() * size_of::<T>(),
                self.raw,
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}
pub struct Launch<'a> {
    stream: &'a CudaStream,
    function: &'a CudaFunction,
    args: Vec<Ptr>,
    wrong_device: bool,
}
impl CudaStream {
    pub fn launch_builder<'a>(&'a self, function: &'a CudaFunction) -> Launch<'a> {
        Launch {
            stream: self,
            function,
            args: Vec::new(),
            wrong_device: false,
        }
    }
}
pub trait PushKernelArg<A> {
    fn arg(&mut self, arg: A) -> &mut Self;
}
impl<'a, T: DeviceRepr> PushKernelArg<&'a T> for Launch<'a> {
    fn arg(&mut self, arg: &'a T) -> &mut Self {
        self.args.push(std::ptr::from_ref(arg).cast_mut().cast());
        self
    }
}
impl<'a, T> PushKernelArg<&'a CudaSlice<T>> for Launch<'a> {
    fn arg(&mut self, arg: &'a CudaSlice<T>) -> &mut Self {
        self.wrong_device |= arg.stream.ctx.id != self.stream.ctx.id;
        self.args
            .push(std::ptr::from_ref(&arg.addr).cast_mut().cast());
        self
    }
}
impl<'a, T> PushKernelArg<&'a mut CudaSlice<T>> for Launch<'a> {
    fn arg(&mut self, arg: &'a mut CudaSlice<T>) -> &mut Self {
        self.wrong_device |= arg.stream.ctx.id != self.stream.ctx.id;
        self.args
            .push(std::ptr::from_ref(&arg.addr).cast_mut().cast());
        self
    }
}
impl Launch<'_> {
    /// # Safety
    /// The supplied parameters must match the kernel ABI and all device
    /// allocations must remain valid until the queued kernel completes.
    pub unsafe fn launch(&mut self, cfg: LaunchConfig) -> Result<Option<()>> {
        let (x, y, z) = cfg.grid_dim;
        let (i, j, k) = cfg.block_dim;
        if x.checked_mul(i).is_none() || y.checked_mul(j).is_none() || z.checked_mul(k).is_none() {
            return Err(DriverError::new(
                tensor_engine_core::ErrorCode::SizeOverflow,
                "HIP launch exceeds 32-bit work-item range",
            ));
        }
        if self.function.module.ctx.id != self.stream.ctx.id || self.wrong_device {
            return Err(invalid());
        }
        self.stream.ctx.bind_to_thread()?;
        // SAFETY: caller guarantees parameter layout and device lifetimes.
        // HIP reads the array of host argument pointers during submission.
        unsafe {
            hip!(hipModuleLaunchKernel(
                self.function.raw,
                x,
                y,
                z,
                i,
                j,
                k,
                cfg.shared_mem_bytes,
                self.stream.raw,
                self.args.as_mut_ptr(),
                null_mut()
            ))
        }
        .map(|()| None)
    }
}

impl CudaGraph {
    pub(crate) fn launch(&self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        // SAFETY: the common graph owner retains the captured allocations.
        unsafe { result::graph::launch(self.raw, self.stream.raw) }
    }
}
impl<T> CudaSlice<T> {
    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }
}
impl<T> PinnedHostSlice<T> {
    pub(crate) fn as_ptr(&self) -> Result<*const T> {
        Ok(self.as_slice()?.as_ptr())
    }
}
impl LaunchConfig {
    pub fn for_num_elems(n: u32) -> Self {
        Self {
            grid_dim: (n.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}
