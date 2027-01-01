//! Tensors that the engine keeps between calls.

use std::ffi::c_void;
use std::ops::Deref;
use std::rc::Rc;

use tensor_engine_core::memory::{Held, Space, hold};
use tensor_engine_core::{
    BufferView, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::{Limit, Loop, Source, Start};
use tensor_engine_runtime::execute_packed;

use crate::model::{array, null};
use crate::{
    SharedDevice, TE_MAX_RANK, catch, input, measure, report, size, te_batch, te_error, te_model,
    te_model_result,
};
#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
use crate::{gpu::Gpu, lock_device};

/// One immutable tensor, in host memory or on the device that computed it.
pub struct te_tensor {
    descriptor: TensorDescriptor,
    storage: Storage,
}

enum Storage {
    Host(Memory),
    #[cfg(any(
        all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
        all(feature = "metal", target_os = "macos")
    ))]
    Device(std::sync::Arc<crate::gpu::GraphBuffer>),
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
    fn zeros(descriptor: &TensorDescriptor) -> Result<Self, TensorError> {
        Ok(Self {
            descriptor: descriptor.clone(),
            storage: Storage::Host(Memory::zeroed(descriptor.byte_size(1)?)?),
        })
    }

    fn byte_len(&self) -> Result<usize, TensorError> {
        self.descriptor.byte_size(1)
    }

    fn read(&self, data: &mut [u8]) -> Result<(), TensorError> {
        match &self.storage {
            Storage::Host(memory) => {
                data.copy_from_slice(as_bytes(memory.view().as_slice()?));
                Ok(())
            }
            #[cfg(any(
                all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
                all(feature = "metal", target_os = "macos")
            ))]
            Storage::Device(buffer) => crate::gpu::read(buffer, data),
        }
    }

    /// A copy in host memory, unless it is there already.
    fn to_host(&self) -> Result<Option<Memory>, TensorError> {
        match &self.storage {
            Storage::Host(_) => Ok(None),
            #[cfg(any(
                all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
                all(feature = "metal", target_os = "macos")
            ))]
            Storage::Device(buffer) => {
                let mut memory = Memory::zeroed(self.byte_len()?)?;
                crate::gpu::read(buffer, memory.bytes_mut())?;
                Ok(Some(memory))
            }
        }
    }

    fn batch<'a>(&'a self, copy: &'a Option<Memory>) -> TensorBatch<'a> {
        let data = match (&self.storage, copy) {
            (_, Some(memory)) | (Storage::Host(memory), None) => memory.view(),
            // The device has the elements.
            #[cfg(any(
                all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
                all(feature = "metal", target_os = "macos")
            ))]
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
        encoding: 0,
        rank: 0,
        shape: [0; TE_MAX_RANK],
        byte_len: 0,
    };
    // SAFETY: guaranteed by the caller.
    if let Some(tensor) = unsafe { tensor.as_ref() } {
        result.dtype = tensor.descriptor.dtype as u32;
        result.encoding = tensor.descriptor.encoding as u32;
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
    // SAFETY: same contract, no deferred access.
    unsafe { te_tensor_read_async(tensor, data, byte_len, std::ptr::null_mut(), error) }
}

/// Completion fence for a copy into caller-owned storage.
pub struct te_readback {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    _copy: tensor_engine_metal::Readback,
}

/// Like te_tensor_read, with optional deferred completion.
///
/// # Safety
/// Same as te_tensor_read. A non-null fence must point to writable space
/// for one pointer. Keep the destination allocated and exclusively available
/// to the engine until te_readback_wait consumes the returned fence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_tensor_read_async(
    tensor: *const te_tensor,
    data: *mut c_void,
    byte_len: u64,
    fence: *mut *mut te_readback,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let tensor = unsafe { tensor.as_ref() }.ok_or_else(|| null("tensor"))?;
        if !fence.is_null() {
            // SAFETY: caller supplies writable pointer storage.
            unsafe { fence.write(std::ptr::null_mut()) };
        }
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
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if !fence.is_null()
            && let Storage::Device(source) = &tensor.storage
        {
            // SAFETY: the tensor holds a completed result, and the caller
            // owns the destination until the fence has been consumed.
            let copy = unsafe { source.read_async(data)? };
            // SAFETY: non-null writable output pointer.
            unsafe { fence.write(Box::into_raw(Box::new(te_readback { _copy: copy }))) };
            return Ok(());
        }
        tensor.read(data)
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Complete a read and free its fence. NULL is a synchronous completion.
///
/// # Safety
/// The fence is null or a live, exclusively owned te_tensor_read_async result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_readback_wait(fence: *mut te_readback) {
    if !fence.is_null() {
        // SAFETY: the caller transfers ownership exactly once.
        drop(unsafe { Box::from_raw(fence) });
    }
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

/// Asks the caller whether to stop. Not 0 means yes.
pub type te_cancel = Option<unsafe extern "C" fn(context: *mut c_void) -> i32>;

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
/// - `is_cancelled` can be called with `context` on this thread during the
///   call. It returns normally.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_run(
    model: *const te_model,
    inputs: *const *const te_tensor,
    input_count: u64,
    outputs: *mut *mut te_tensor,
    output_count: u64,
    is_cancelled: te_cancel,
    context: *mut c_void,
    error: *mut te_error,
) -> i32 {
    let outcome = measure(|| {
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
        let can_batch = is_cancelled.is_none();
        // SAFETY: guaranteed by the caller.
        let is_cancelled = || is_cancelled.is_some_and(|f| unsafe { f(context) } != 0);
        let results = match &model.repeat {
            None => run(model, &inputs, output_count)?,
            Some(repeat) => {
                check_output_count(repeat.collect.len(), output_count)?;
                run_loop(model, repeat, &inputs, can_batch, is_cancelled)?
            }
        };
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

fn check_output_count(expected: usize, actual: u64) -> Result<(), TensorError> {
    if actual == expected as u64 {
        return Ok(());
    }
    Err(TensorError::new(
        ErrorCode::OutputMismatch,
        format!("model has {expected} outputs, not {actual}"),
    ))
}

/// A tensor that a loop needs, but not its caller.
struct Kept {
    tensor: te_tensor,
    _held: Held,
}

impl Kept {
    fn new(tensor: te_tensor) -> Result<Self, TensorError> {
        let space = match tensor.storage {
            Storage::Host(_) => Space::Host,
            #[cfg(any(
                all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
                all(feature = "metal", target_os = "macos")
            ))]
            Storage::Device(_) => Space::Device,
        };
        let held = hold(space, tensor.byte_len()?);
        Ok(Self {
            tensor,
            _held: held,
        })
    }
}

/// A value that goes through a loop.
#[derive(Clone)]
enum Value<'a> {
    Borrowed(&'a te_tensor),
    Owned(Rc<Kept>),
}

impl Deref for Value<'_> {
    type Target = te_tensor;

    fn deref(&self) -> &te_tensor {
        match self {
            Value::Borrowed(tensor) => tensor,
            Value::Owned(kept) => &kept.tensor,
        }
    }
}

/// Results of the steps, joined along the first axis.
struct Collected {
    // Drop the fence before the destination on cancellation or failure.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pending: Option<tensor_engine_metal::Readback>,
    descriptor: TensorDescriptor,
    data: Vec<u8>,
    held: Held,
}

impl Collected {
    /// Results will have the type `step`, except for the first axis.
    fn new(step: &TensorDescriptor) -> Result<Self, TensorError> {
        let mut descriptor = step.clone();
        match descriptor.shape.first_mut() {
            Some(dim) => *dim = 0,
            None => {
                return Err(TensorError::new(
                    ErrorCode::ShapeMismatch,
                    "a collected value has rank 0",
                ));
            }
        }
        Ok(Self {
            descriptor,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            pending: None,
            data: Vec::new(),
            held: hold(Space::Host, 0),
        })
    }

    fn push(&mut self, value: &te_tensor) -> Result<(), TensorError> {
        let (all, new) = (&mut self.descriptor.shape, &value.descriptor.shape);
        if new.is_empty() || new[1..] != all[1..] {
            return Err(TensorError::new(
                ErrorCode::ShapeMismatch,
                format!("collected {new:?} after {all:?}"),
            ));
        }
        all[0] += new[0];
        #[cfg(all(feature = "metal", target_os = "macos"))]
        drop(self.pending.take());
        let old = self.data.len();
        let bytes = value.byte_len()?;
        self.data.try_reserve(bytes).map_err(|error| {
            TensorError::new(
                ErrorCode::ResourceExhausted,
                format!("cannot allocate {bytes} bytes: {error}"),
            )
        })?;
        self.held.resize(self.data.capacity());
        self.data.resize(old + bytes, 0);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Storage::Device(source) = &value.storage {
            // SAFETY: results are complete. The fence precedes data in drop
            // order, and we drain it before any resize or export.
            self.pending = Some(unsafe { source.read_async(&mut self.data[old..])? });
            return Ok(());
        }
        value.read(&mut self.data[old..])
    }

    fn finish(self) -> Result<te_tensor, TensorError> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        drop(self.pending);
        let _held = hold(Space::Host, self.data.len());
        let mut memory = Memory::zeroed(self.data.len())?;
        memory.bytes_mut().copy_from_slice(&self.data);
        Ok(te_tensor {
            descriptor: self.descriptor,
            storage: Storage::Host(memory),
        })
    }
}

/// The element of a `UInt32` tensor that has only one.
fn read_one(tensor: &te_tensor, what: &str) -> Result<u32, TensorError> {
    if tensor.byte_len()? != size_of::<u32>() {
        return Err(TensorError::new(
            ErrorCode::ShapeMismatch,
            format!(
                "{what} has shape {:?}, not one element",
                tensor.descriptor.shape
            ),
        ));
    }
    let mut bytes = [0; size_of::<u32>()];
    tensor.read(&mut bytes)?;
    Ok(u32::from_ne_bytes(bytes))
}

mod pair;

fn run_loop(
    model: &te_model,
    repeat: &Loop,
    inputs: &[&te_tensor],
    can_batch: bool,
    is_cancelled: impl Fn() -> bool,
) -> Result<Vec<te_tensor>, TensorError> {
    let expected = model.bound_input_count();
    if inputs.len() != expected {
        return Err(TensorError::new(
            ErrorCode::InputMismatch,
            format!("model has {expected} inputs, got {}", inputs.len()),
        ));
    }
    let limit = match repeat.limit {
        Limit::Fixed(limit) => limit,
        Limit::Input(index) => read_one(inputs[index], "the limit")?,
    };
    let mut values: Vec<_> = inputs.iter().map(|&input| Value::Borrowed(input)).collect();
    for start in &repeat.states {
        if let Start::Zeros(descriptor) = start {
            let zeros = Kept::new(te_tensor::zeros(descriptor)?)?;
            values.push(Value::Owned(Rc::new(zeros)));
        }
    }
    // Otherwise, every step would copy them.
    let mut values = place_on_device(model, values)?;
    let mut zeros = values.split_off(expected).into_iter();
    for start in &repeat.states {
        values.extend(match start {
            Start::Input(index) => Some(values[*index].clone()),
            Start::Zeros(_) => zeros.next(),
        });
    }

    // Checks the first step, and gives types to the results of no steps.
    let types = values.iter().map(|value| value.descriptor.clone());
    let first = model.resolve(types.collect())?;
    let mut collected = (repeat.collect.iter())
        .map(|&index| Collected::new(&first.output_descriptors()[index]))
        .collect::<Result<Vec<_>, _>>()?;

    let mut pair = None;
    if can_batch && repeat.until.is_none() && limit > 1 {
        let types: Vec<_> = first
            .graph()
            .inputs()
            .iter()
            .map(|&id| first.descriptor(id).unwrap().clone())
            .collect();
        // Keep a single specialization, including a negative decision.
        // Release the lock before execution and device acquisition.
        let fuse = std::env::var_os("TE_SUBMISSION_FUSION").as_deref() == Some("1".as_ref());
        let (graph, paired) = {
            let mut cache = model.loop_plan.lock().unwrap_or_else(|p| p.into_inner());
            if cache
                .as_ref()
                .is_none_or(|p| p.limit != limit || p.types != types || p.fuse != fuse)
            {
                let mut graph = first.batch_loop(repeat, limit);
                let paired = graph.is_none() && fuse;
                if paired {
                    graph = pair::plan(&first, repeat, limit, &types);
                }
                *cache = Some(crate::model::LoopPlan {
                    types: types.clone(),
                    limit,
                    fuse,
                    paired,
                    graph: graph.map(std::sync::Arc::new),
                });
            }
            let plan = cache.as_ref().unwrap();
            (plan.graph.clone(), plan.paired)
        };
        if paired {
            pair = graph.map(|graph| (graph, types));
        } else if let Some(graph) = graph {
            let plan = graph.resolve(&types)?;
            let step: Vec<_> = values.iter().map(|v| &**v).collect();
            let results = run_resolved(model, &step, &plan)?;
            for sample in results.chunks_exact(collected.len()) {
                for (history, tensor) in collected.iter_mut().zip(sample) {
                    history.push(tensor)?;
                }
            }
            return collected.into_iter().map(Collected::finish).collect();
        }
    }
    // A pair has the same state, input bindings and output order as
    // the original body. Only its second step can be observed.
    let paired = pair
        .as_ref()
        .map(|(g, types)| g.resolve(types))
        .transpose()?;
    let width = if paired.is_some() { 2 } else { 1 };
    for batch in 1..=limit / width {
        let tick = batch * width;
        if is_cancelled() {
            return Err(TensorError::new(ErrorCode::Cancelled, "cancelled"));
        }
        let step: Vec<&te_tensor> = values.iter().map(|value| &**value).collect();
        let output_count = model.graph.outputs().len() as u64;
        let results = match &paired {
            Some(plan) => run_resolved(model, &step, plan)?,
            None => run(model, &step, output_count)?,
        };
        let results: Vec<_> = results
            .into_iter()
            .map(|result| Kept::new(result).map(Rc::new))
            .collect::<Result<_, _>>()?;
        if let Some(index) = repeat.until
            && read_one(&results[index].tensor, "the value of until")? != 0
        {
            break;
        }
        // Skip the host copy and history allocation, never the state update.
        if tick.is_multiple_of(repeat.collect_every.get()) || (repeat.collect_last && tick == limit)
        {
            for (collected, &index) in collected.iter_mut().zip(&repeat.collect) {
                collected.push(&results[index].tensor)?;
            }
        }
        let next: Vec<_> = (repeat.next.iter())
            .map(|&source| match source {
                Source::Input(index) => values[index].clone(),
                Source::Output(index) => Value::Owned(results[index].clone()),
            })
            .collect();
        values.truncate(expected);
        values.extend(next);
    }
    collected.into_iter().map(Collected::finish).collect()
}

/// Copies values to the device if it runs the model.
fn place_on_device<'a>(
    model: &te_model,
    values: Vec<Value<'a>>,
) -> Result<Vec<Value<'a>>, TensorError> {
    #[cfg(any(
        all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
        all(feature = "metal", target_os = "macos")
    ))]
    if model.runs_on_device() {
        let mut device = lock_device();
        if let Some(device) = device.as_mut() {
            let upload = |value: Value<'a>| {
                let Storage::Host(memory) = &value.storage else {
                    return Ok(value);
                };
                Ok(Value::Owned(Rc::new(Kept::new(te_tensor {
                    descriptor: value.descriptor.clone(),
                    storage: Storage::Device(device.upload(memory.view())?),
                })?)))
            };
            return values.into_iter().map(upload).collect();
        }
    }
    let _ = model;
    Ok(values)
}

fn hold_copies(copies: &[Option<Memory>]) -> Held {
    let bytes = copies.iter().flatten().map(|copy| copy.byte_len).sum();
    hold(Space::Host, bytes)
}

fn run(
    model: &te_model,
    inputs: &[&te_tensor],
    output_count: u64,
) -> Result<Vec<te_tensor>, TensorError> {
    let types = inputs.iter().map(|input| input.descriptor.clone());
    let resolved = model.resolve(types.collect())?;
    check_output_count(resolved.output_descriptors().len(), output_count)?;
    run_resolved(model, inputs, &resolved)
}

fn run_resolved(
    model: &te_model,
    inputs: &[&te_tensor],
    resolved: &tensor_engine_ir::ResolvedGraph<'_>,
) -> Result<Vec<te_tensor>, TensorError> {
    let descriptors = resolved.output_descriptors();
    let cache_keys = model.bind(
        |index, _| Some(model.cache_keys[index]),
        vec![None; inputs.len()],
    )?;

    #[cfg(any(
        all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
        all(feature = "metal", target_os = "macos")
    ))]
    if model.runs_on_device() {
        let mut device = lock_device();
        if let Some(device) = device.as_mut() {
            let results = run_on_device(device, model, resolved, inputs, &cache_keys)?;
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
    let _held = hold_copies(&copies);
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
        resolved,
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

#[cfg(any(
    all(any(feature = "cuda", feature = "rocm"), target_os = "linux"),
    all(feature = "metal", target_os = "macos")
))]
fn run_on_device(
    device: &mut Gpu,
    model: &te_model,
    graph: &tensor_engine_ir::ResolvedGraph<'_>,
    inputs: &[&te_tensor],
    cache_keys: &[Option<[u8; 16]>],
) -> Result<Vec<std::sync::Arc<crate::gpu::GraphBuffer>>, TensorError> {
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
    let _held = hold_copies(&copies);
    let batches = inputs.iter().zip(&copies).map(|(x, copy)| x.batch(copy));
    let bound = model.bind(|_, shared| shared.clone(), batches.collect())?;
    let buffers = model.bind(|_, _| None, buffers)?;
    device.run(model.id, graph, &bound, &buffers, cache_keys)
}
