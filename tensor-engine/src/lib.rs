#![doc = include_str!("../docs/c-api.md")]
// The names match the C header.
#![allow(non_camel_case_types)]

#[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
use tensor_engine_cuda as accelerator;
#[cfg(all(target_os = "linux", feature = "rocm"))]
use tensor_engine_rocm as accelerator;

mod backend;
pub use backend::{
    te_backend_report, te_backend_step, te_model_execute_checked, te_model_preflight,
};
mod codec;
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
mod gpu;
#[cfg(all(feature = "metal", target_os = "macos"))]
#[path = "metal.rs"]
mod gpu;
mod model;
mod tensor;

pub use codec::{te_decode, te_decode_on_device, te_decode_scratch_bytes, te_encoded_block};

pub use model::{
    TE_MAX_RANK, TE_UNKNOWN_DIM, te_graph_shared_inputs, te_model, te_model_check_on_device,
    te_model_execute, te_model_execute_cancellable, te_model_execute_on_device, te_model_has_loop,
    te_model_input_count, te_model_input_dtype, te_model_input_encoding, te_model_load,
    te_model_output_count, te_model_output_dtype, te_model_output_encoding, te_model_output_shapes,
    te_model_release, te_model_resolve, te_model_result, te_query, te_query_cancel,
    te_query_create, te_query_release, te_shared,
};

pub use tensor::{
    te_cancel, te_model_run, te_readback, te_readback_wait, te_tensor, te_tensor_create,
    te_tensor_read, te_tensor_read_async, te_tensor_release, te_tensor_type,
};

use std::any::Any;
use std::ffi::{c_char, c_void};
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use tensor_engine_core::memory::{Space, peak, reset_peaks};
use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MatmulAccelerator, MutableBufferView, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError, infer_matmul,
};
use tensor_engine_cpu::matmul;
use tensor_engine_ir::ResolvedGraph;

#[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
mod queued;

/// The device for graphs and products with constant inputs, set by `te_gpu_set_device`.
/// `None` means the CPU computes everything.
static DEVICE: Mutex<Option<SelectedDevice>> = Mutex::new(None);

#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
type SelectedDevice = gpu::Gpu;
#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
type SelectedDevice = NoDevice;

/// What `te_device_constant_bytes` returns. Reading it does not wait for the
/// device.
static CONSTANT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Exclusive use of `DEVICE`. Updates `CONSTANT_BYTES` at the end.
pub(crate) struct DeviceLock(MutexGuard<'static, Option<SelectedDevice>>);

pub(crate) fn lock_device() -> DeviceLock {
    DeviceLock(DEVICE.lock().unwrap_or_else(|error| error.into_inner()))
}

impl Deref for DeviceLock {
    type Target = Option<SelectedDevice>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for DeviceLock {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for DeviceLock {
    fn drop(&mut self) {
        let bytes = (self.0.as_ref()).map_or(0, |device| device.constant_bytes());
        CONSTANT_BYTES.store(bytes as u64, Ordering::Relaxed);
    }
}

/// The device of a build without GPU support. It has no values.
#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
pub(crate) enum NoDevice {}

#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
impl MatmulAccelerator for NoDevice {
    fn forget(&mut self, _: &[u8; 16]) {
        match *self {}
    }

    fn matmul(
        &mut self,
        _: &[u8; 16],
        _: &TensorBatch<'_>,
        _: &TensorBatch<'_>,
        _: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        match *self {}
    }
}

#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
impl NoDevice {
    fn constant_bytes(&self) -> usize {
        match *self {}
    }

    fn release(&mut self, _: u64) {
        match *self {}
    }

    fn execute(
        &mut self,
        _: u64,
        _: &ResolvedGraph<'_>,
        _: &[TensorBatch<'_>],
        _: &[Option<[u8; 16]>],
        _: &mut [TensorBatchOutput<'_>],
    ) -> Result<(), TensorError> {
        match *self {}
    }
}

/// Runs a graph of `model` on the selected device. Returns false if none is
/// selected. CUDA host graphs on engine-owned streams use bounded admission.
pub(crate) fn execute_on_device(
    model: u64,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    cache_keys: &[Option<[u8; 16]>],
    outputs: &mut [TensorBatchOutput<'_>],
    cancellation: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> Result<bool, TensorError> {
    #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
    if let Some(result) = queued::execute(model, graph, inputs, cache_keys, outputs, cancellation) {
        return result.map(|()| true);
    }
    #[cfg(not(all(target_os = "linux", feature = "cuda", not(feature = "rocm"))))]
    let _ = cancellation;
    let mut device = lock_device();
    let Some(device) = device.as_mut() else {
        return Ok(false);
    };
    device.execute(model, graph, inputs, cache_keys, outputs)?;
    Ok(true)
}

/// Runs a graph between buffers in the memory of the selected device, see `te_model_execute_on_device`.
///
/// # Safety
///
/// As for `Gpu::execute_on_device`.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
pub(crate) unsafe fn execute_in_device_memory(
    model: u64,
    graph: &ResolvedGraph<'_>,
    inputs: &[(TensorBatch<'_>, Option<u64>)],
    cache_keys: &[Option<[u8; 16]>],
    outputs: &[(u64, usize)],
    cu_stream: *mut c_void,
) -> Result<(), TensorError> {
    let mut device = lock_device();
    let Some(device) = device.as_mut() else {
        return Err(TensorError::new(
            ErrorCode::ResourceExhausted,
            "no device is selected",
        ));
    };
    // SAFETY: guaranteed by the caller.
    unsafe { device.execute_on_device(model, graph, inputs, cache_keys, outputs, cu_stream) }
}

#[cfg(not(all(any(feature = "cuda", feature = "rocm"), target_os = "linux")))]
pub(crate) unsafe fn execute_in_device_memory(
    _: u64,
    _: &ResolvedGraph<'_>,
    _: &[(TensorBatch<'_>, Option<u64>)],
    _: &[Option<[u8; 16]>],
    _: &[(u64, usize)],
    _: *mut c_void,
) -> Result<(), TensorError> {
    Err(TensorError::new(
        ErrorCode::ResourceExhausted,
        "this build has no GPU support",
    ))
}

/// See `te_model_check_on_device`.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
pub(crate) fn check_graph_on_device(
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
) -> Result<(), TensorError> {
    let mut device = lock_device();
    match device.as_mut() {
        Some(device) => device.batch_rows(graph, inputs, 2).map(|_| ()),
        None => Err(TensorError::new(
            ErrorCode::ResourceExhausted,
            "no device is selected",
        )),
    }
}

#[cfg(not(all(any(feature = "cuda", feature = "rocm"), target_os = "linux")))]
pub(crate) fn check_graph_on_device(
    _: &ResolvedGraph<'_>,
    _: &[TensorBatch<'_>],
) -> Result<(), TensorError> {
    Err(TensorError::new(
        ErrorCode::ResourceExhausted,
        "this build has no GPU support",
    ))
}

/// Frees what the device keeps for a model.
pub(crate) fn release_on_device(model: u64) {
    #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
    queued::release(model);
    let mut device = lock_device();
    if let Some(device) = device.as_mut() {
        device.release(model);
    }
}

/// The device that is selected when a product starts, if any.
///
/// Locks `DEVICE` for one product at a time, so that calls that compute on the
/// CPU run at the same time.
pub(crate) struct SharedDevice;

impl MatmulAccelerator for SharedDevice {
    fn forget(&mut self, identity: &[u8; 16]) {
        let mut device = lock_device();
        if let Some(device) = device.as_mut() {
            device.forget(identity);
        }
    }

    fn matmul(
        &mut self,
        cache_key: &[u8; 16],
        lhs: &TensorBatch<'_>,
        rhs: &TensorBatch<'_>,
        output: &mut TensorBatchOutput<'_>,
    ) -> Result<bool, TensorError> {
        let mut device = lock_device();
        match device.as_mut() {
            Some(device) => device.matmul(cache_key, lhs, rhs, output),
            None => Ok(false),
        }
    }
}

/// Opens the device with the given ordinal, from 0.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
fn open_device(ordinal: usize) -> Result<gpu::Gpu, TensorError> {
    gpu::Gpu::open(ordinal)
}

/// Opens the device with the given ordinal, from 0, on the caller's stream.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
fn open_device_on_stream(ordinal: usize, cu_stream: *mut c_void) -> Result<gpu::Gpu, TensorError> {
    // SAFETY: `te_gpu_set_stream` makes the caller guarantee that the stream belongs to the device and outlives it.
    unsafe { crate::accelerator::CachedDevice::with_external_stream(ordinal, cu_stream as _) }
        .map(gpu::Gpu::new)
}

#[cfg(not(all(any(feature = "cuda", feature = "rocm"), target_os = "linux")))]
fn open_device_on_stream(_: usize, _: *mut c_void) -> Result<SelectedDevice, TensorError> {
    Err(TensorError::new(
        tensor_engine_core::ErrorCode::ResourceExhausted,
        "this build has no GPU support",
    ))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn open_device(ordinal: usize) -> Result<gpu::Gpu, TensorError> {
    gpu::Gpu::open(ordinal)
}

#[cfg(not(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
)))]
fn open_device(_: usize) -> Result<NoDevice, TensorError> {
    Err(TensorError::new(
        tensor_engine_core::ErrorCode::ResourceExhausted,
        "this build has no GPU support",
    ))
}

pub const TE_ABI_VERSION: u32 = 3;
pub const TE_OK: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_descriptor {
    pub dtype: u32,
    pub encoding: u32,
    pub rank: u32,
    pub shape: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_batch {
    pub descriptor: te_descriptor,
    pub data: *const c_void,
    pub byte_len: u64,
    pub rows: u64,
    pub is_constant: u8,
    /// Identity of a constant: 16 bytes that are equal only for equal
    /// contents. NULL if the caller gives none.
    pub cache_key: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_batch_output {
    pub descriptor: te_descriptor,
    pub data: *mut c_void,
    pub byte_len: u64,
    pub rows: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct te_matmul_result {
    pub dtype: u32,
    pub rank: u32,
    pub shape: [u64; 2],
    pub byte_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_error {
    pub message: [c_char; 256],
}

/// Selects a CUDA or HIP ordinal on Linux or the default Metal device (0) on macOS for models with shared
/// inputs and for products with constant inputs, or the CPU only if `index` is
/// negative. The previous
/// device, with its cached shared inputs, is dropped.
///
/// # Safety
///
/// `error` is null or points to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_gpu_set_device(index: i32, error: *mut te_error) -> i32 {
    let outcome = catch(|| {
        let device = if index < 0 {
            None
        } else {
            Some(open_device(index as usize)?)
        };
        #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
        {
            let queue = if index >= 0 {
                Some(queued::open(index as usize)?)
            } else {
                None
            };
            queued::replace(device, queue);
        }
        #[cfg(not(all(target_os = "linux", feature = "cuda", not(feature = "rocm"))))]
        {
            *lock_device() = device;
        }
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Drops the device copy of the constant with `identity`, which must point to 16 bytes. The copy is dropped only
/// when the device keeps one; without a device there is nothing to drop.
///
/// # Safety
///
/// `identity` must point to 16 readable bytes, and `error` is null or points to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_forget_constant(identity: *const u8, error: *mut te_error) -> i32 {
    let outcome = catch(|| {
        if identity.is_null() {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "the identity is null",
            ));
        }
        // SAFETY: guaranteed by the caller.
        let identity = unsafe { *identity.cast::<[u8; 16]>() };
        use tensor_engine_core::MatmulAccelerator as _;
        if let Some(device) = lock_device().as_mut() {
            device.forget(&identity);
        }
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Like `te_gpu_set_device`, but the products run on `cu_stream`, a `CUstream` of the primary context of the device
/// `index`, which the caller owns. Work queued on the stream before a product runs before it, in stream order, and
/// the products are queued on the stream, so the caller can order its own work after them.
///
/// The stream must stay valid until the device is replaced by another call to `te_gpu_set_device` or
/// `te_gpu_set_stream`, or until the process exits. A negative `index` is an error here: use `te_gpu_set_device`
/// with -1 to return to the CPU. The previous device is dropped, with its cached shared inputs.
///
/// # Safety
///
/// `cu_stream` is a valid `CUstream` of the device's primary context, and `error` is null or points to writable
/// memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_gpu_set_stream(
    index: i32,
    cu_stream: *mut c_void,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        if index < 0 {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "the device index of a stream is negative",
            ));
        }
        if cu_stream.is_null() {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "the stream is null",
            ));
        }
        let device = open_device_on_stream(index as usize, cu_stream)?;
        #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
        queued::replace(Some(device), None);
        #[cfg(not(all(target_os = "linux", feature = "cuda", not(feature = "rocm"))))]
        {
            *lock_device() = Some(device);
        }
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

#[unsafe(no_mangle)]
pub extern "C" fn te_abi_version() -> u32 {
    TE_ABI_VERSION
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct te_memory {
    pub host_bytes: u64,
    pub device_bytes: u64,
}

/// The most memory that the last call on this thread that computed something
/// used at once, besides its inputs, outputs and shared inputs.
#[unsafe(no_mangle)]
pub extern "C" fn te_last_call_memory() -> te_memory {
    te_memory {
        host_bytes: peak(Space::Host) as u64,
        device_bytes: peak(Space::Device) as u64,
    }
}

/// Device memory of the shared inputs and constants that stay there between
/// calls, for the whole process.
#[unsafe(no_mangle)]
pub extern "C" fn te_device_constant_bytes() -> u64 {
    let bytes = CONSTANT_BYTES.load(Ordering::Relaxed);
    #[cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
    let bytes = bytes + queued::constant_bytes();
    bytes
}

/// Determines the output type and size of [`te_matmul`] without data.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `shape` points to `rank` readable values.
/// - `result` and `error` point to writable memory, possibly uninitialized,
///   that nothing else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_matmul_resolve(
    lhs: *const te_descriptor,
    rhs: *const te_descriptor,
    rows: u64,
    result: *mut te_matmul_result,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: the caller guarantees that non-null pointers are valid.
        let (lhs, rhs) = unsafe { (lhs.as_ref(), rhs.as_ref()) };
        let (Some(lhs), Some(rhs), false) = (lhs, rhs, result.is_null()) else {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "lhs, rhs, or result is null",
            ));
        };
        // SAFETY: the caller guarantees the shape pointers.
        let (lhs, rhs) = unsafe { (descriptor(lhs)?, descriptor(rhs)?) };
        let output = infer_matmul(&lhs, &rhs)?;
        let mut shape = [0; 2];
        for (to, &dim) in shape.iter_mut().zip(&output.shape) {
            *to = dim as u64;
        }
        let value = te_matmul_result {
            dtype: output.dtype as u32,
            rank: output.rank() as u32,
            shape,
            byte_len: output.byte_size(size(rows)?)? as u64,
        };
        // SAFETY: not null, and guaranteed by the caller to be writable.
        unsafe { result.write(value) };
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Multiplies each row of `lhs` by the matching row of `rhs`.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `shape` points to `rank` readable values.
/// - Input `data` points to `byte_len` initialized bytes that nothing
///   modifies during the call.
/// - Output `data` points to `byte_len` writable bytes, possibly
///   uninitialized, that nothing else accesses during the call.
/// - `error` points to writable memory, possibly uninitialized, that nothing
///   else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_matmul(
    lhs: *const te_batch,
    rhs: *const te_batch,
    output: *const te_batch_output,
    error: *mut te_error,
) -> i32 {
    let result = measure(|| {
        // SAFETY: the caller guarantees that non-null pointers are valid.
        let (lhs, rhs, output) = unsafe { (lhs.as_ref(), rhs.as_ref(), output.as_ref()) };
        let (Some(lhs), Some(rhs), Some(output)) = (lhs, rhs, output) else {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "lhs, rhs, or output is null",
            ));
        };
        check_cache_key(rhs, "rhs")?;
        let identity = rhs.cache_key;
        // SAFETY: the caller guarantees the shape and data pointers.
        let (lhs, rhs, mut output) = unsafe { (input(lhs)?, input(rhs)?, output_batch(output)?) };
        // As in `te_model_execute`: a product with a constant right operand that has an identity may run on the device.
        // SAFETY: a non-null identity points to 16 bytes, guaranteed by the caller.
        let identity = (!identity.is_null()).then(|| unsafe { *identity.cast::<[u8; 16]>() });
        if let Some(identity) = identity
            && SharedDevice.matmul(&identity, &lhs, &rhs, &mut output)?
        {
            return Ok(());
        }
        matmul(&lhs, &rhs, &mut output)
    });

    // SAFETY: guaranteed by the caller.
    unsafe { report(&result, error) }
}

/// Like [`te_matmul`], but `lhs.data` and `output.data` are addresses in the memory of the selected device. `rhs` is a
/// constant in host memory with a cache key. The product is queued on `cu_stream`, and the call does not wait for it.
///
/// It never runs on the CPU: without a selected device it fails.
///
/// # Safety
///
/// As for [`te_matmul`], except that `lhs.data` and `output.data` point to device memory of the primary context of the
/// selected device, valid until the work that this call queues on `cu_stream`, a stream of that context, is done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_matmul_on_device(
    lhs: *const te_batch,
    rhs: *const te_batch,
    output: *const te_batch_output,
    cu_stream: *mut c_void,
    error: *mut te_error,
) -> i32 {
    let result = measure(|| {
        // SAFETY: the caller guarantees that non-null pointers are valid.
        let (lhs, rhs, output) = unsafe { (lhs.as_ref(), rhs.as_ref(), output.as_ref()) };
        let (Some(lhs), Some(rhs), Some(output), false) = (lhs, rhs, output, cu_stream.is_null())
        else {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "lhs, rhs, output, or the stream is null",
            ));
        };
        check_cache_key(rhs, "rhs")?;
        if rhs.cache_key.is_null() || lhs.is_constant != 0 {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                "a product in device memory needs a constant rhs with a cache key, and an lhs that is not constant",
            ));
        }
        if lhs.rows != output.rows || lhs.rows != rhs.rows {
            return Err(TensorError::new(
                ErrorCode::RowCountMismatch,
                format!(
                    "row counts are {} (lhs), {} (rhs), {} (output)",
                    lhs.rows, rhs.rows, output.rows
                ),
            ));
        }
        // SAFETY: the caller guarantees the pointers of `rhs`, the shapes, the device memory and the stream.
        unsafe { matmul_on_device(lhs, rhs, output, cu_stream) }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&result, error) }
}

/// # Safety
///
/// As for [`te_matmul_on_device`]. `rhs.cache_key` is not null.
#[cfg(all(any(feature = "cuda", feature = "rocm"), target_os = "linux"))]
unsafe fn matmul_on_device(
    lhs: &te_batch,
    rhs: &te_batch,
    output: &te_batch_output,
    cu_stream: *mut c_void,
) -> Result<(), TensorError> {
    // SAFETY: guaranteed by the caller.
    let (matrix, cache_key, lhs_type, output_type) = unsafe {
        (
            input(rhs)?,
            *rhs.cache_key.cast::<[u8; 16]>(),
            descriptor(&lhs.descriptor)?,
            descriptor(&output.descriptor)?,
        )
    };
    let product = crate::accelerator::DeviceProduct {
        lhs: &lhs_type,
        lhs_data: lhs.data as u64,
        lhs_bytes: size(lhs.byte_len)?,
        output: &output_type,
        output_data: output.data as u64,
        output_bytes: size(output.byte_len)?,
        rows: size(lhs.rows)?,
    };
    let mut device = lock_device();
    let Some(device) = device.as_mut() else {
        return Err(TensorError::new(
            ErrorCode::ResourceExhausted,
            "no device is selected",
        ));
    };
    // SAFETY: guaranteed by the caller.
    unsafe { device.matmul_on_device(&cache_key, &product, &matrix, cu_stream) }
}

#[cfg(not(all(any(feature = "cuda", feature = "rocm"), target_os = "linux")))]
unsafe fn matmul_on_device(
    _: &te_batch,
    _: &te_batch,
    _: &te_batch_output,
    _: *mut c_void,
) -> Result<(), TensorError> {
    Err(TensorError::new(
        ErrorCode::ResourceExhausted,
        "this build has no GPU support",
    ))
}

/// Sets the message and returns the code.
///
/// # Safety
///
/// `error` must be null or valid for writes. It may be uninitialized.
unsafe fn report(result: &Result<(), TensorError>, error: *mut te_error) -> i32 {
    let (code, message) = match result {
        Ok(()) => (TE_OK, ""),
        Err(e) => (e.code() as i32, e.message()),
    };
    // SAFETY: guaranteed by the caller.
    unsafe { write_message(error, message) };
    code
}

/// Turns a panic into an `Internal` error, so that it cannot cross the ABI.
fn catch(f: impl FnOnce() -> Result<(), TensorError>) -> Result<(), TensorError> {
    // Unwind safety: on failure the caller discards all results, which are the
    // only state that `f` changes.
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        Err(TensorError::new(
            ErrorCode::Internal,
            format!("panic: {}", panic_message(&*payload)),
        ))
    })
}

/// Like [`catch`], for a call that computes something, whose memory
/// `te_last_call_memory` returns.
fn measure(f: impl FnOnce() -> Result<(), TensorError>) -> Result<(), TensorError> {
    reset_peaks();
    catch(f)
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message
    } else {
        "unknown cause"
    }
}

/// # Safety
///
/// `batch.descriptor.shape` and `batch.data` must be null or as described
/// for [`te_matmul`], for all of `'a`.
unsafe fn input<'a>(batch: &te_batch) -> Result<TensorBatch<'a>, TensorError> {
    check_cache_key(batch, "input")?;
    Ok(TensorBatch {
        // SAFETY: guaranteed by the caller.
        descriptor: unsafe { descriptor(&batch.descriptor)? },
        // SAFETY: guaranteed by the caller.
        data: unsafe { BufferView::from_raw_parts(batch.data.cast(), size(batch.byte_len)?) },
        rows: size(batch.rows)?,
        is_constant: batch.is_constant != 0,
    })
}

/// Checks that an cache_key is given only for a constant.
fn check_cache_key(batch: &te_batch, name: &str) -> Result<(), TensorError> {
    if !batch.cache_key.is_null() && batch.is_constant == 0 {
        return Err(TensorError::new(
            ErrorCode::InputMismatch,
            format!("{name} has an cache_key, but it is not a constant"),
        ));
    }
    Ok(())
}

/// # Safety
///
/// `batch.descriptor.shape` and `batch.data` must be null or as described
/// for [`te_matmul`], for all of `'a`.
unsafe fn output_batch<'a>(batch: &te_batch_output) -> Result<TensorBatchOutput<'a>, TensorError> {
    Ok(TensorBatchOutput {
        // SAFETY: guaranteed by the caller.
        descriptor: unsafe { descriptor(&batch.descriptor)? },
        // SAFETY: guaranteed by the caller.
        data: unsafe {
            MutableBufferView::from_raw_parts(batch.data.cast(), size(batch.byte_len)?)
        },
        rows: size(batch.rows)?,
    })
}

/// # Safety
///
/// `raw.shape` must be null or point to `raw.rank` readable values.
unsafe fn descriptor(raw: &te_descriptor) -> Result<TensorDescriptor, TensorError> {
    let (dtype, encoding) = element(raw)?;
    let shape = if raw.rank == 0 {
        &[]
    } else if raw.shape.is_null() {
        return Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            format!("shape of rank {} is null", raw.rank),
        ));
    } else {
        // SAFETY: not null, and guaranteed by the caller to hold `rank`
        // values.
        unsafe { slice::from_raw_parts(raw.shape, size(raw.rank.into())?) }
    };
    let shape = shape
        .iter()
        .map(|&dim| size(dim))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TensorDescriptor::encoded(dtype, encoding, shape))
}

fn element(raw: &te_descriptor) -> Result<(DType, Encoding), TensorError> {
    Ok((
        DType::try_from(raw.dtype)?,
        Encoding::try_from(raw.encoding)?,
    ))
}

fn size(value: u64) -> Result<usize, TensorError> {
    usize::try_from(value).map_err(|_| {
        TensorError::new(
            ErrorCode::SizeOverflow,
            format!("{value} does not fit in usize"),
        )
    })
}

/// Writes `message`, cut at a character boundary if it is too long.
///
/// # Safety
///
/// `error` must be null or valid for writes. It may be uninitialized.
unsafe fn write_message(error: *mut te_error, message: &str) {
    if error.is_null() {
        return;
    }
    let mut buffer = [0 as c_char; 256];
    let end = message.floor_char_boundary(buffer.len() - 1);
    for (to, &from) in buffer.iter_mut().zip(&message.as_bytes()[..end]) {
        *to = from as c_char;
    }
    // SAFETY: not null, and guaranteed by the caller to be writable.
    unsafe { error.write(te_error { message: buffer }) };
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::mem::MaybeUninit;

    use super::*;

    #[test]
    fn panics_become_internal_errors() {
        for panic in [
            (|| panic!("fixed")) as fn() -> Result<(), TensorError>,
            || panic!("{}", "formatted"),
        ] {
            let error = catch(panic).unwrap_err();
            assert_eq!(error.code(), ErrorCode::Internal);
            assert!(error.message().starts_with("panic: f"));
        }
    }

    /// A CPU product in one thread must not wait for a product in another.
    #[test]
    fn products_without_an_identity_do_not_wait_for_the_device() {
        let _busy = lock_device();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (x, w, mut y) = ([2.0f32], [3.0f32], [0.0f32]);
            let (vector, matrix) = ([1u64], [1u64; 2]);
            let descriptor = |shape: &[u64]| te_descriptor {
                dtype: DType::Float32 as u32,
                encoding: 0,
                rank: shape.len() as u32,
                shape: shape.as_ptr(),
            };
            let batch = |shape: &[u64], data: &[f32], is_constant| te_batch {
                descriptor: descriptor(shape),
                data: data.as_ptr().cast(),
                byte_len: 4,
                rows: 1,
                is_constant,
                cache_key: std::ptr::null(),
            };
            let output = te_batch_output {
                descriptor: descriptor(&vector),
                data: y.as_mut_ptr().cast(),
                byte_len: 4,
                rows: 1,
            };
            let (lhs, rhs) = (batch(&vector, &x, 0), batch(&matrix, &w, 1));
            // SAFETY: all pointers are valid.
            let code = unsafe { te_matmul(&lhs, &rhs, &output, std::ptr::null_mut()) };
            let _ = sender.send((code, y));
        });
        let result = receiver.recv_timeout(std::time::Duration::from_secs(60));
        assert_eq!(result, Ok((TE_OK, [6.0])));
    }

    #[test]
    fn long_messages_are_cut_between_characters() {
        let written = |message: &str| {
            let mut error = MaybeUninit::uninit();
            // SAFETY: `error` is writable.
            unsafe { write_message(error.as_mut_ptr(), message) };
            // SAFETY: `write_message` initialized the whole struct.
            let error = unsafe { error.assume_init() };
            // SAFETY: `write_message` always adds a terminator.
            let text = unsafe { CStr::from_ptr(error.message.as_ptr()) };
            text.to_str().unwrap().to_owned()
        };
        assert_eq!(written("short"), "short");
        assert_eq!(written(&"x".repeat(255)), "x".repeat(255));
        assert_eq!(written(&"x".repeat(256)), "x".repeat(255));
        // 3-byte characters: 255 = 85 * 3, then shifted by one byte.
        assert_eq!(written(&"行".repeat(100)), "行".repeat(85));
        let shifted = format!("x{}", "行".repeat(100));
        assert_eq!(written(&shifted), format!("x{}", "行".repeat(84)));
    }
}

/// Compiles and runs the examples of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
