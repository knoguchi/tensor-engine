//! Tensors that the engine keeps between calls.

use std::ffi::c_void;

use tensor_engine_core::{
    BufferView, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_runtime::execute_packed;

use crate::model::{array, null};
#[cfg(all(feature = "cuda", target_os = "linux"))]
use crate::{DEVICE, gpu::Gpu};
use crate::{
    SharedDevice, TE_MAX_RANK, catch, input, report, size, te_batch, te_error, te_model,
    te_model_result,
};

/// One immutable tensor, in host memory or on the device that computed it.
pub struct te_tensor {
    descriptor: TensorDescriptor,
    storage: Storage,
}

enum Storage {
    Host(Memory),
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Device(std::sync::Arc<tensor_engine_cuda::GraphBuffer>),
}

/// Initialized bytes, aligned for every element type.
struct Memory {
    words: Vec<u64>,
    byte_len: usize,
}

impl Memory {
    fn zeroed(byte_len: usize) -> Result<Self, TensorError> {
        let len = byte_len.div_ceil(size_of::<u64>());
        let mut words = Vec::new();
        words.try_reserve_exact(len).map_err(|error| {
            TensorError::new(
                ErrorCode::ResourceExhausted,
                format!("cannot allocate {byte_len} bytes: {error}"),
            )
        })?;
        words.resize(len, 0);
        Ok(Self { words, byte_len })
    }

    fn view(&self) -> BufferView<'_> {
        // SAFETY: the words cover `byte_len` initialized bytes.
        unsafe { BufferView::from_raw_parts(self.words.as_ptr().cast(), self.byte_len) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and all bytes are valid for `u64`.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.byte_len) }
    }
}

impl te_tensor {
    fn byte_len(&self) -> Result<usize, TensorError> {
        self.descriptor.byte_size(1)
    }

    fn read(&self, data: &mut [u8]) -> Result<(), TensorError> {
        match &self.storage {
            Storage::Host(memory) => {
                data.copy_from_slice(as_bytes(memory.view().as_slice()?));
                Ok(())
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Storage::Device(buffer) => buffer.read(data),
        }
    }

    /// A copy in host memory, unless it is there already.
    fn to_host(&self) -> Result<Option<Memory>, TensorError> {
        match &self.storage {
            Storage::Host(_) => Ok(None),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Storage::Device(buffer) => {
                let mut memory = Memory::zeroed(self.byte_len()?)?;
                buffer.read(memory.bytes_mut())?;
                Ok(Some(memory))
            }
        }
    }

    fn batch<'a>(&'a self, copy: &'a Option<Memory>) -> TensorBatch<'a> {
        let data = match (&self.storage, copy) {
            (_, Some(memory)) | (Storage::Host(memory), None) => memory.view(),
            // The device has the elements.
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            (Storage::Device(_), None) => BufferView::from_slice::<u32>(&[]),
        };
        TensorBatch {
            descriptor: self.descriptor.clone(),
            data,
            rows: 1,
            is_constant: false,
        }
    }
}

fn as_bytes(values: &[i8]) -> &[u8] {
    // SAFETY: both types are single bytes that allow all values.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

/// Copies one tensor from the caller's memory.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - What `value` points to is as for [`te_matmul`](crate::te_matmul).
/// - `tensor` and `error` point to writable memory, possibly uninitialized,
///   that nothing else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_tensor_create(
    value: *const te_batch,
    tensor: *mut *mut te_tensor,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        if tensor.is_null() {
            return Err(null("tensor"));
        }
        // SAFETY: guaranteed by the caller.
        let value = unsafe { value.as_ref() }.ok_or_else(|| null("value"))?;
        // SAFETY: guaranteed by the caller.
        let value = unsafe { input(value)? };
        if value.rows != 1 {
            return Err(TensorError::new(
                ErrorCode::RowCountMismatch,
                format!("a tensor is one row, not {}", value.rows),
            ));
        }
        value.check("value")?;
        let mut memory = Memory::zeroed(value.data.byte_len())?;
        let bytes = as_bytes(value.data.as_slice::<i8>()?);
        memory.bytes_mut().copy_from_slice(bytes);
        let value = Box::new(te_tensor {
            descriptor: value.descriptor,
            storage: Storage::Host(memory),
        });
        // SAFETY: not null, and guaranteed by the caller to be writable.
        unsafe { tensor.write(Box::into_raw(value)) };
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Describes a tensor. All fields are 0 for null.
///
/// # Safety
///
/// `tensor` must be null or a tensor that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_tensor_type(tensor: *const te_tensor) -> te_model_result {
    let mut result = te_model_result {
        dtype: 0,
        rank: 0,
        shape: [0; TE_MAX_RANK],
        byte_len: 0,
    };
    // SAFETY: guaranteed by the caller.
    if let Some(tensor) = unsafe { tensor.as_ref() } {
        result.dtype = tensor.descriptor.dtype as u32;
        result.rank = tensor.descriptor.rank() as u32;
        for (to, &dim) in result.shape.iter_mut().zip(&tensor.descriptor.shape) {
            *to = dim as u64;
        }
        // The size was checked when the tensor was made.
        result.byte_len = tensor.byte_len().unwrap_or(0) as u64;
    }
    result
}

/// Copies the elements to the caller's memory.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `tensor` is a tensor that is not released yet.
/// - `data` points to `byte_len` writable bytes, possibly uninitialized, and
///   `error` to writable memory, that nothing else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_tensor_read(
    tensor: *const te_tensor,
    data: *mut c_void,
    byte_len: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let tensor = unsafe { tensor.as_ref() }.ok_or_else(|| null("tensor"))?;
        let expected = tensor.byte_len()?;
        if size(byte_len)? != expected {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                format!("the tensor has {expected} bytes, not {byte_len}"),
            ));
        }
        if expected == 0 {
            return Ok(());
        }
        if data.is_null() {
            return Err(null("data"));
        }
        // SAFETY: guaranteed by the caller. The bytes are initialized before
        // a reference to them exists.
        let data = unsafe {
            data.write_bytes(0, expected);
            std::slice::from_raw_parts_mut(data.cast::<u8>(), expected)
        };
        tensor.read(data)
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Frees a tensor.
///
/// # Safety
///
/// `tensor` must be null or a tensor that is not released yet and that no
/// other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_tensor_release(tensor: *mut te_tensor) {
    if !tensor.is_null() {
        // SAFETY: `Box::into_raw` made it, and the caller releases it once.
        drop(unsafe { Box::from_raw(tensor) });
    }
}

/// Computes the outputs for one row, and keeps them.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `model` is a loaded model that is not released yet.
/// - `inputs` points to `input_count` tensors that are not released yet.
/// - `outputs` points to `output_count` writable pointers and `error` to
///   writable memory, possibly uninitialized, that nothing else accesses
///   during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_run(
    model: *const te_model,
    inputs: *const *const te_tensor,
    input_count: u64,
    outputs: *mut *mut te_tensor,
    output_count: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        // SAFETY: guaranteed by the caller.
        let inputs = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|input| unsafe { input.as_ref() }.ok_or_else(|| null("input")))
            .collect::<Result<Vec<_>, _>>()?;
        if outputs.is_null() {
            return Err(null("outputs"));
        }
        let results = run(model, &inputs, output_count)?;
        for (index, result) in results.into_iter().enumerate() {
            // SAFETY: `run` returns `output_count` tensors, for which the
            // caller guarantees space.
            unsafe { outputs.add(index).write(Box::into_raw(Box::new(result))) };
        }
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

fn run(
    model: &te_model,
    inputs: &[&te_tensor],
    output_count: u64,
) -> Result<Vec<te_tensor>, TensorError> {
    let types = inputs.iter().map(|input| input.descriptor.clone());
    let resolved = model.resolve(types.collect())?;
    let descriptors = resolved.output_descriptors();
    if output_count != descriptors.len() as u64 {
        return Err(TensorError::new(
            ErrorCode::OutputMismatch,
            format!(
                "model has {} outputs, not {output_count}",
                descriptors.len()
            ),
        ));
    }
    let cache_keys = model.bind(
        |index, _| Some(model.cache_keys[index]),
        vec![None; inputs.len()],
    )?;

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if model.runs_on_device() {
        let mut device = DEVICE.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(device) = device.as_mut() {
            let results = run_on_device(device, model, &resolved, inputs, &cache_keys)?;
            return Ok(results
                .into_iter()
                .zip(descriptors)
                .map(|(buffer, descriptor)| te_tensor {
                    descriptor: descriptor.clone(),
                    storage: Storage::Device(buffer),
                })
                .collect());
        }
    }

    let copies = (inputs.iter())
        .map(|input| input.to_host())
        .collect::<Result<Vec<_>, _>>()?;
    let batches = inputs.iter().zip(&copies).map(|(x, copy)| x.batch(copy));
    let bound = model.bind(|_, shared| shared.clone(), batches.collect())?;
    let mut results = descriptors
        .iter()
        .map(|descriptor| Memory::zeroed(descriptor.byte_size(1)?))
        .collect::<Result<Vec<_>, _>>()?;
    let mut outputs: Vec<_> = results
        .iter_mut()
        .zip(descriptors)
        .map(|(memory, descriptor)| TensorBatchOutput {
            descriptor: descriptor.clone(),
            // SAFETY: the memory lives as long as the view, which is its only
            // user until then.
            data: unsafe {
                MutableBufferView::from_raw_parts(memory.words.as_mut_ptr().cast(), memory.byte_len)
            },
            rows: 1,
        })
        .collect();
    execute_packed(
        &resolved,
        &bound,
        &cache_keys,
        &mut outputs,
        Some(&mut SharedDevice),
        &model.packed,
    )?;
    drop(outputs);
    Ok(results
        .into_iter()
        .zip(descriptors)
        .map(|(memory, descriptor)| te_tensor {
            descriptor: descriptor.clone(),
            storage: Storage::Host(memory),
        })
        .collect())
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn run_on_device(
    device: &mut Gpu,
    model: &te_model,
    graph: &tensor_engine_ir::ResolvedGraph<'_>,
    inputs: &[&te_tensor],
    cache_keys: &[Option<[u8; 16]>],
) -> Result<Vec<std::sync::Arc<tensor_engine_cuda::GraphBuffer>>, TensorError> {
    let mut buffers = Vec::with_capacity(inputs.len());
    let mut copies = Vec::with_capacity(inputs.len());
    for input in inputs {
        match &input.storage {
            Storage::Device(buffer) if device.has(buffer) => {
                buffers.push(Some(buffer.clone()));
                copies.push(None);
            }
            // Of the host, or of a device that was selected before.
            _ => {
                buffers.push(None);
                copies.push(input.to_host()?);
            }
        }
    }
    let batches = inputs.iter().zip(&copies).map(|(x, copy)| x.batch(copy));
    let bound = model.bind(|_, shared| shared.clone(), batches.collect())?;
    let buffers = model.bind(|_, _| None, buffers)?;
    device.run(model.id, graph, &bound, &buffers, cache_keys)
}
