//! Loading and execution of graphs.

use std::ffi::{c_char, c_void};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_ir::{
    Cardinality, Graph, Loop, MAX_RANK, PartialShape, Program, ResolvedGraph, ShapeConstraint,
    TensorType, ValueId,
};
use tensor_engine_runtime::{PackedInputs, execute_packed};

use crate::{
    SharedDevice, catch, check_graph_on_device, descriptor, element, execute_in_device_memory,
    execute_on_device, input, measure, output_batch, release_on_device, report, size, te_batch,
    te_batch_output, te_descriptor, te_error,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub const TE_MAX_RANK: usize = MAX_RANK;

/// A dimension that is not known, see [`te_model_output_shapes`].
pub const TE_UNKNOWN_DIM: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct te_shared {
    pub descriptor: te_descriptor,
    pub data: *const c_void,
    pub byte_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct te_model_result {
    pub dtype: u32,
    pub encoding: u32,
    pub rank: u32,
    pub shape: [u64; TE_MAX_RANK],
    pub byte_len: u64,
}

/// The type of the elements of a tensor, and how they are stored.
type Element = (DType, Encoding);

/// A graph with its shared inputs.
#[derive(Debug)]
pub struct te_model {
    /// Names the model on the device.
    pub(crate) id: u64,
    pub(crate) graph: Graph,
    /// If set, `graph` is one step of it.
    pub(crate) repeat: Option<Loop>,
    pub(crate) loop_plan: std::sync::Mutex<Option<LoopPlan>>,
    /// Bound to the shared inputs, in order. The lifetime is really that of
    /// the model: the caller of `te_model_load` keeps the data until then.
    shared_inputs: Vec<TensorBatch<'static>>,
    /// Identity of each shared input, generated at load. The shared inputs do not change
    /// while the model exists, so the cache_key stays valid.
    pub(crate) cache_keys: Vec<[u8; 16]>,
    /// Copies of the shared inputs for products on the CPU, made on first use.
    pub(crate) packed: PackedInputs,
}

#[derive(Debug)]
pub(crate) struct LoopPlan {
    pub types: Vec<TensorDescriptor>,
    pub limit: u32,
    pub fuse: bool,
    pub paired: bool,
    pub graph: Option<std::sync::Arc<Graph>>,
}

impl Drop for te_model {
    fn drop(&mut self) {
        release_on_device(self.id);
    }
}

impl te_model {
    /// Whether a device should run the whole graph. Without shared inputs, only
    /// products with constants are worth the transfer.
    pub(crate) fn runs_on_device(&self) -> bool {
        !self.shared_inputs.is_empty()
    }

    fn input_count(&self) -> usize {
        self.graph.inputs().len() - self.shared_inputs.len()
    }

    /// The graph values that the caller gets, which are the collected ones of a
    /// loop.
    fn outputs(&self) -> Vec<ValueId> {
        let outputs = self.graph.outputs();
        match &self.repeat {
            None => outputs.to_vec(),
            Some(repeat) => repeat.collect.iter().map(|&i| outputs[i]).collect(),
        }
    }

    /// Without the states of a loop.
    pub(crate) fn bound_input_count(&self) -> usize {
        self.input_count() - self.repeat.as_ref().map_or(0, |repeat| repeat.states.len())
    }

    pub(crate) fn check_no_loop(&self) -> Result<(), TensorError> {
        match self.repeat {
            None => Ok(()),
            Some(_) => Err(TensorError::new(
                ErrorCode::InvalidGraph,
                "the outputs of a loop have no size before it ends, use te_model_run",
            )),
        }
    }

    /// Merges shared inputs and inputs into the order of the graph inputs.
    pub(crate) fn bind<T>(
        &self,
        shared_input: impl Fn(usize, &TensorBatch<'static>) -> T,
        inputs: Vec<T>,
    ) -> Result<Vec<T>, TensorError> {
        if inputs.len() != self.input_count() {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                format!(
                    "model has {} inputs, got {}",
                    self.input_count(),
                    inputs.len()
                ),
            ));
        }
        let (mut shared_inputs, mut inputs) =
            (self.shared_inputs.iter().enumerate(), inputs.into_iter());
        let bound = self
            .graph
            .inputs()
            .iter()
            .filter_map(|&id| match self.graph.cardinality(id) {
                Cardinality::Shared => shared_inputs
                    .next()
                    .map(|(index, shared_batch)| shared_input(index, shared_batch)),
                Cardinality::PerRow => inputs.next(),
            });
        Ok(bound.collect())
    }

    /// The type of an input that `te_model_execute` gets.
    fn input_type(&self, index: u64) -> Option<&TensorType> {
        let inputs = self.graph.inputs().iter();
        let mut inputs = inputs
            .filter(|&&id| self.graph.cardinality(id) == Cardinality::PerRow)
            .take(self.bound_input_count());
        let id = inputs.nth(usize::try_from(index).ok()?)?;
        Some(self.graph.value_type(*id))
    }

    fn output_type(&self, index: u64) -> Option<&TensorType> {
        let id = *self.outputs().get(usize::try_from(index).ok()?)?;
        Some(self.graph.value_type(id))
    }

    fn output_shapes(
        &self,
        mut inputs: Vec<(Element, PartialShape)>,
    ) -> Result<Vec<PartialShape>, TensorError> {
        for (index, (element, _)) in inputs.iter().enumerate() {
            if (self.input_type(index as u64)).is_some_and(|ty| element_of(ty) != *element) {
                return Err(TensorError::new(
                    ErrorCode::InputMismatch,
                    format!("input {index} is {element:?}"),
                ));
            }
        }
        if inputs.len() != self.bound_input_count() {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                format!(
                    "model has {} inputs, got {}",
                    self.bound_input_count(),
                    inputs.len()
                ),
            ));
        }
        // `bind` counts the states of a loop too, which have no shape of their own.
        let states = self.input_count() - inputs.len();
        inputs.extend((0..states).map(|_| ((DType::Float32, Encoding::Plain), Vec::new())));
        let shared = |_: usize, batch: &TensorBatch<'static>| {
            let shape = batch.descriptor.shape.iter().copied().map(Some).collect();
            ((batch.descriptor.dtype, batch.descriptor.encoding), shape)
        };
        let mut shapes: Vec<_> = (self.bind(shared, inputs)?.into_iter())
            .map(|(_, shape)| shape)
            .collect();
        shapes.truncate(shapes.len() - states);
        Program::output_shapes_of(&self.graph, self.repeat.as_ref(), &shapes)
    }

    pub(crate) fn resolve(
        &self,
        inputs: Vec<TensorDescriptor>,
    ) -> Result<ResolvedGraph<'_>, TensorError> {
        self.graph
            .resolve(&self.bind(|_, shared_input| shared_input.descriptor.clone(), inputs)?)
    }
}

/// Prepares a graph for execution.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `graph` points to `graph_len` readable bytes.
/// - `shared_inputs` points to `shared_count` values. Each `shape` points to
///   `rank` readable values, and each `data` to `byte_len` initialized
///   bytes that nothing modifies until the model is released.
/// - `model` and `error` point to writable memory, possibly uninitialized,
///   that nothing else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_load(
    graph: *const c_char,
    graph_len: u64,
    shared_inputs: *const te_shared,
    shared_count: u64,
    model: *mut *mut te_model,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        if model.is_null() {
            return Err(null("model"));
        }
        // SAFETY: guaranteed by the caller.
        let (text, shared_inputs) = unsafe {
            (
                array(graph.cast::<u8>(), graph_len, "graph")?,
                array(shared_inputs, shared_count, "shared_inputs")?,
            )
        };
        let Program { graph, repeat } = parse(text)?;

        let declared: Vec<_> = graph
            .inputs()
            .iter()
            .filter(|&&id| graph.cardinality(id) == Cardinality::Shared)
            .collect();
        if declared.len() != shared_inputs.len() {
            return Err(TensorError::new(
                ErrorCode::InputMismatch,
                format!(
                    "graph declares {} shared inputs, got {}",
                    declared.len(),
                    shared_inputs.len()
                ),
            ));
        }
        let shared_inputs = shared_inputs
            .iter()
            .zip(declared)
            .enumerate()
            .map(|(index, (shared_input, &id))| {
                let batch = TensorBatch {
                    // SAFETY: guaranteed by the caller.
                    descriptor: unsafe { descriptor(&shared_input.descriptor)? },
                    // SAFETY: the caller guarantees the data until the model
                    // is released, and nothing uses it after that.
                    data: unsafe {
                        BufferView::from_raw_parts(
                            shared_input.data.cast(),
                            size(shared_input.byte_len)?,
                        )
                    },
                    rows: 1,
                    is_constant: true,
                };
                let declared = graph.value_type(id);
                if !declared.accepts(&batch.descriptor) {
                    return Err(TensorError::new(
                        ErrorCode::InputMismatch,
                        format!(
                            "shared_input {index} is {:?}, declared as {declared:?}",
                            batch.descriptor
                        ),
                    ));
                }
                batch.check(&format!("shared_input {index}"))?;
                Ok(batch)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let cache_keys = shared_inputs.iter().map(|_| random_cache_key()).collect();
        let packed = PackedInputs::new(&graph);
        let value = Box::into_raw(Box::new(te_model {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            graph,
            repeat,
            loop_plan: Default::default(),
            shared_inputs,
            cache_keys,
            packed,
        }));
        // SAFETY: not null, and guaranteed by the caller to be writable.
        unsafe { model.write(value) };
        Ok(())
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Returns the number of inputs without the shared inputs, or 0 for null.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_input_count(model: *const te_model) -> u64 {
    // SAFETY: guaranteed by the caller.
    unsafe { model.as_ref() }.map_or(0, |model| model.bound_input_count() as u64)
}

/// Returns the number of outputs, or 0 for null.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_output_count(model: *const te_model) -> u64 {
    // SAFETY: guaranteed by the caller.
    unsafe { model.as_ref() }.map_or(0, |model| model.outputs().len() as u64)
}

/// Returns 1 if the graph has a loop, and 0 otherwise or for null.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_has_loop(model: *const te_model) -> u8 {
    // SAFETY: guaranteed by the caller.
    unsafe { model.as_ref() }.map_or(0, |model| model.repeat.is_some().into())
}

/// Returns the element type of an input, or 0 if there is none.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_input_dtype(model: *const te_model, index: u64) -> u32 {
    // SAFETY: guaranteed by the caller.
    let model = unsafe { model.as_ref() };
    let ty = model.and_then(|model| model.input_type(index));
    ty.map_or(0, |ty| ty.dtype as u32)
}

/// Returns how the elements of an input are stored, or 0 if there is none.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_input_encoding(model: *const te_model, index: u64) -> u32 {
    // SAFETY: guaranteed by the caller.
    let model = unsafe { model.as_ref() };
    let ty = model.and_then(|model| model.input_type(index));
    ty.map_or(0, |ty| ty.encoding as u32)
}

/// Returns the element type of an output, or 0 if there is none.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_output_dtype(model: *const te_model, index: u64) -> u32 {
    // SAFETY: guaranteed by the caller.
    let model = unsafe { model.as_ref() };
    let ty = model.and_then(|model| model.output_type(index));
    ty.map_or(0, |ty| ty.dtype as u32)
}

/// Returns how the elements of an output are stored, or 0 if there is none.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_output_encoding(model: *const te_model, index: u64) -> u32 {
    // SAFETY: guaranteed by the caller.
    let model = unsafe { model.as_ref() };
    let ty = model.and_then(|model| model.output_type(index));
    ty.map_or(0, |ty| ty.encoding as u32)
}

fn element_of(ty: &TensorType) -> Element {
    (ty.dtype, ty.encoding)
}

/// Determines the output types and sizes of [`te_model_execute`].
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `model` is a loaded model that is not released yet.
/// - `inputs` points to `input_count` values, whose `shape` points to
///   `rank` readable values.
/// - `results` points to `result_count` writable values and `error` to
///   writable memory, possibly uninitialized, that nothing else accesses
///   during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_resolve(
    model: *const te_model,
    inputs: *const te_descriptor,
    input_count: u64,
    rows: u64,
    results: *mut te_model_result,
    result_count: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        model.check_no_loop()?;
        // SAFETY: guaranteed by the caller.
        let inputs = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|input| unsafe { descriptor(input) })
            .collect::<Result<_, _>>()?;
        let resolved = model.resolve(inputs)?;
        let rows = size(rows)?;
        let values = resolved
            .output_descriptors()
            .iter()
            .map(|output| {
                let mut shape = [0; TE_MAX_RANK];
                for (to, &dim) in shape.iter_mut().zip(&output.shape) {
                    *to = dim as u64;
                }
                Ok(te_model_result {
                    dtype: output.dtype as u32,
                    encoding: output.encoding as u32,
                    rank: output.rank() as u32,
                    shape,
                    byte_len: output.byte_size(rows)? as u64,
                })
            })
            .collect::<Result<Vec<_>, TensorError>>()?;
        // SAFETY: guaranteed by the caller.
        unsafe { write_results(&values, results, result_count) }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Determines the ranks of the outputs before the shapes of all inputs are known,
/// also for a graph with a loop.
///
/// A dimension of `inputs` can be `TE_UNKNOWN_DIM`. So is a dimension of a result that
/// depends on it, or on the number of steps of a loop. `byte_len` is always 0.
///
/// # Safety
///
/// As for [`te_model_resolve`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_output_shapes(
    model: *const te_model,
    inputs: *const te_descriptor,
    input_count: u64,
    results: *mut te_model_result,
    result_count: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        // SAFETY: guaranteed by the caller.
        let inputs = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|input| unsafe { partial_descriptor(input) })
            .collect::<Result<Vec<_>, _>>()?;
        let shapes = model.output_shapes(inputs)?;
        let values: Vec<_> = (model.outputs().into_iter().zip(shapes))
            .map(|(id, shape)| {
                let mut to = [0; TE_MAX_RANK];
                for (to, dim) in to.iter_mut().zip(&shape) {
                    *to = dim.map_or(TE_UNKNOWN_DIM, |dim| dim as u64);
                }
                let ty = model.graph.value_type(id);
                te_model_result {
                    dtype: ty.dtype as u32,
                    encoding: ty.encoding as u32,
                    rank: shape.len() as u32,
                    shape: to,
                    byte_len: 0,
                }
            })
            .collect();
        // SAFETY: guaranteed by the caller.
        unsafe { write_results(&values, results, result_count) }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Reads the types of the shared inputs that a graph declares, to bind data
/// that comes without a shape.
///
/// Writes their number to `count`. `results` may be null to get only that, and
/// otherwise has space for `result_count` values, which must be the number.
/// Fails if a shared input is declared without a shape.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `graph` points to `graph_len` readable bytes.
/// - `results` points to `result_count` writable values, `count` and `error` to
///   writable memory, possibly uninitialized, that nothing else accesses
///   during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_graph_shared_inputs(
    graph: *const c_char,
    graph_len: u64,
    results: *mut te_model_result,
    result_count: u64,
    count: *mut u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        if count.is_null() {
            return Err(null("count"));
        }
        // SAFETY: guaranteed by the caller.
        let text = unsafe { array(graph.cast::<u8>(), graph_len, "graph")? };
        let Program { graph, .. } = parse(text)?;
        let values = (graph.inputs().iter())
            .filter(|&&id| graph.cardinality(id) == Cardinality::Shared)
            .enumerate()
            .map(|(index, &id)| {
                let ty = graph.value_type(id);
                let ShapeConstraint::Fixed(dims) = &ty.shape else {
                    return Err(TensorError::new(
                        ErrorCode::InvalidGraph,
                        format!("shared input {index} is declared without a shape"),
                    ));
                };
                let mut shape = [0; TE_MAX_RANK];
                for (to, &dim) in shape.iter_mut().zip(dims) {
                    *to = dim as u64;
                }
                let descriptor = TensorDescriptor::encoded(ty.dtype, ty.encoding, dims.clone());
                descriptor.check_encoding()?;
                Ok(te_model_result {
                    dtype: ty.dtype as u32,
                    encoding: ty.encoding as u32,
                    rank: dims.len() as u32,
                    shape,
                    byte_len: descriptor.byte_size(1)? as u64,
                })
            })
            .collect::<Result<Vec<_>, TensorError>>()?;
        // SAFETY: not null, and guaranteed by the caller.
        unsafe { count.write(values.len() as u64) };
        if results.is_null() {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller.
        unsafe { write_results(&values, results, result_count) }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// # Safety
///
/// `raw.shape` must be null or point to `raw.rank` readable values.
unsafe fn partial_descriptor(raw: &te_descriptor) -> Result<(Element, PartialShape), TensorError> {
    // SAFETY: guaranteed by the caller.
    let shape = unsafe { array(raw.shape, raw.rank.into(), "shape")? };
    let shape = (shape.iter())
        .map(|&dim| match dim {
            TE_UNKNOWN_DIM => Ok(None),
            _ => size(dim).map(Some),
        })
        .collect::<Result<_, _>>()?;
    Ok((element(raw)?, shape))
}

fn parse(text: &[u8]) -> Result<Program, TensorError> {
    let text = str::from_utf8(text).map_err(|error| {
        TensorError::new(ErrorCode::InvalidGraph, format!("graph text: {error}"))
    })?;
    text.parse()
}

/// # Safety
///
/// `results` must be null or point to `result_count` writable values.
unsafe fn write_results(
    values: &[te_model_result],
    results: *mut te_model_result,
    result_count: u64,
) -> Result<(), TensorError> {
    if result_count != values.len() as u64 {
        return Err(TensorError::new(
            ErrorCode::OutputMismatch,
            format!("there are {} results, not {result_count}", values.len()),
        ));
    }
    if results.is_null() {
        return Err(null("results"));
    }
    // SAFETY: not null, and guaranteed by the caller to have space for
    // `result_count` values, which is the length of `values`.
    unsafe { results.copy_from_nonoverlapping(values.as_ptr(), values.len()) };
    Ok(())
}

/// Computes the outputs for every row.
///
/// # Safety
///
/// Each pointer must be null or valid for its type for the whole call:
///
/// - `model` is a loaded model that is not released yet.
/// - `inputs` points to `input_count` values and `outputs` to
///   `output_count` values. What these point to is as for
///   [`te_matmul`](crate::te_matmul), and no two outputs overlap.
/// - `error` points to writable memory, possibly uninitialized, that nothing
///   else accesses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_execute(
    model: *const te_model,
    inputs: *const te_batch,
    input_count: u64,
    outputs: *const te_batch_output,
    output_count: u64,
    error: *mut te_error,
) -> i32 {
    // SAFETY: the nullable query adds no pointer requirements for this entry point.
    unsafe {
        te_model_execute_cancellable(
            model,
            inputs,
            input_count,
            outputs,
            output_count,
            std::ptr::null(),
            error,
        )
    }
}

/// A one-shot cancellation flag. The caller keeps it alive through execution.
pub struct te_query {
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    submitted: std::sync::atomic::AtomicBool,
}

#[unsafe(no_mangle)]
pub extern "C" fn te_query_create() -> *mut te_query {
    Box::into_raw(Box::new(te_query {
        cancelled: Default::default(),
        submitted: Default::default(),
    }))
}

/// # Safety
/// The handle must be live for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_query_cancel(query: *const te_query) {
    // SAFETY: the caller keeps the handle live.
    if let Some(query) = unsafe { query.as_ref() } {
        query
            .cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

/// # Safety
/// No calls may be using this handle when it is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_query_release(query: *mut te_query) {
    if !query.is_null() {
        // SAFETY: the caller relinquishes its only owning pointer.
        drop(unsafe { Box::from_raw(query) });
    }
}

/// # Safety
/// As for te_model_execute. A non-null query must be live and submitted once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_execute_cancellable(
    model: *const te_model,
    inputs: *const te_batch,
    input_count: u64,
    outputs: *const te_batch_output,
    output_count: u64,
    query: *const te_query,
    error: *mut te_error,
) -> i32 {
    use std::sync::atomic::Ordering;
    let outcome = measure(|| {
        // SAFETY: the caller keeps a non-null query live.
        let query = unsafe { query.as_ref() };
        if query.is_some_and(|q| q.submitted.swap(true, Ordering::AcqRel)) {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "query already submitted",
            ));
        }
        let check = || {
            if query.is_some_and(|q| q.cancelled.load(Ordering::Acquire)) {
                Err(TensorError::new(ErrorCode::Cancelled, "query cancelled"))
            } else {
                Ok(())
            }
        };
        check()?;
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        model.check_no_loop()?;
        // SAFETY: guaranteed by the caller.
        let batches = unsafe { array(inputs, input_count, "inputs")? };
        let inputs = batches
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|batch| unsafe { input(batch) })
            .collect::<Result<Vec<_>, _>>()?;
        let call_cache_keys = batches
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|batch| unsafe { cache_key(batch) })
            .collect::<Vec<_>>();
        // SAFETY: guaranteed by the caller.
        let mut outputs = unsafe { array(outputs, output_count, "outputs")? }
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|batch| unsafe { output_batch(batch) })
            .collect::<Result<Vec<TensorBatchOutput<'_>>, _>>()?;

        let types = inputs.iter().map(|input| input.descriptor.clone());
        let resolved = model.resolve(types.collect())?;
        // All outputs have the same number of rows, or `execute` fails.
        let rows = outputs.first().map_or(0, |output| output.rows);
        let shared_input = |_: usize, shared_input: &TensorBatch<'static>| TensorBatch {
            rows,
            ..shared_input.clone()
        };
        let bound = model.bind(shared_input, inputs)?;
        let cache_keys = model.bind(|index, _| Some(model.cache_keys[index]), call_cache_keys)?;
        if model.runs_on_device()
            && execute_on_device(
                model.id,
                &resolved,
                &bound,
                &cache_keys,
                &mut outputs,
                query.map(|q| q.cancelled.clone()),
            )?
        {
            return check();
        }
        execute_packed(
            &resolved,
            &bound,
            &cache_keys,
            &mut outputs,
            Some(&mut SharedDevice),
            &model.packed,
        )?;
        check()
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Like [`te_model_execute`], but the data of the inputs that are not constant and of the outputs is in the memory of
/// the selected device. The outputs are ready for the work queued on `cu_stream` after the call.
///
/// It never runs on the CPU: without a selected device, or with an operation that the device does not support, it fails.
///
/// # Safety
///
/// As for [`te_model_execute`], except that `data` of the outputs and of the inputs that are not constant points to
/// device memory of the primary context of the selected device, valid until the work queued on `cu_stream`, a stream of
/// that context, is done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_execute_on_device(
    model: *const te_model,
    inputs: *const te_batch,
    input_count: u64,
    outputs: *const te_batch_output,
    output_count: u64,
    cu_stream: *mut c_void,
    error: *mut te_error,
) -> i32 {
    let outcome = measure(|| {
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        model.check_no_loop()?;
        if cu_stream.is_null() {
            return Err(null("cu_stream"));
        }
        // SAFETY: guaranteed by the caller.
        let (batches, outputs) = unsafe {
            (
                array(inputs, input_count, "inputs")?,
                array(outputs, output_count, "outputs")?,
            )
        };
        let rows = size(outputs.first().map_or(0, |output| output.rows))?;
        let inputs = batches
            .iter()
            .enumerate()
            .map(|(index, batch)| {
                // The GPU executor replaces rows with the chunk size before
                // runtime validation. Check the caller's counts here.
                if size(batch.rows)? != rows {
                    return Err(TensorError::new(
                        ErrorCode::RowCountMismatch,
                        format!("input {index} has {} rows, output has {rows}", batch.rows),
                    ));
                }
                if batch.is_constant != 0 {
                    // SAFETY: guaranteed by the caller.
                    return Ok((unsafe { input(batch)? }, None));
                }
                // SAFETY: guaranteed by the caller.
                let descriptor = unsafe { descriptor(&batch.descriptor)? };
                check_on_device("input", &descriptor, batch.data, batch.byte_len, batch.rows)?;
                let on_device = TensorBatch {
                    descriptor,
                    data: BufferView::from_slice::<f32>(&[]),
                    rows: size(batch.rows)?,
                    is_constant: false,
                };
                Ok((on_device, Some(batch.data as u64)))
            })
            .collect::<Result<Vec<_>, TensorError>>()?;

        let types = inputs.iter().map(|(input, _)| input.descriptor.clone());
        let resolved = model.resolve(types.collect())?;
        let expected = resolved.output_descriptors();
        if expected.len() != outputs.len() {
            return Err(TensorError::new(
                ErrorCode::OutputMismatch,
                format!(
                    "model has {} outputs, got {}",
                    expected.len(),
                    outputs.len()
                ),
            ));
        }
        let mut addresses = Vec::new();
        for (output, expected) in outputs.iter().zip(expected) {
            // SAFETY: guaranteed by the caller.
            let descriptor = unsafe { descriptor(&output.descriptor)? };
            if descriptor != *expected {
                return Err(TensorError::new(
                    ErrorCode::OutputMismatch,
                    format!("output is {descriptor:?}, expected {expected:?}"),
                ));
            }
            if size(output.rows)? != rows {
                return Err(TensorError::new(
                    ErrorCode::RowCountMismatch,
                    "the outputs have different numbers of rows",
                ));
            }
            check_on_device(
                "output",
                &descriptor,
                output.data,
                output.byte_len,
                output.rows,
            )?;
            addresses.push((output.data as u64, size(output.byte_len)?));
        }
        let shared_input = |_: usize, shared_input: &TensorBatch<'static>| {
            let batch = TensorBatch {
                rows,
                ..shared_input.clone()
            };
            (batch, None)
        };
        let count = inputs.len();
        let bound = model.bind(shared_input, inputs)?;
        let cache_keys = model.bind(|index, _| Some(model.cache_keys[index]), vec![None; count])?;
        if rows == 0 {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller, and the sizes are checked above.
        unsafe {
            execute_in_device_memory(
                model.id,
                &resolved,
                &bound,
                &cache_keys,
                &addresses,
                cu_stream,
            )
        }
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

/// Checks that the selected device can compute the outputs from inputs of these types, none of which is constant, so that
/// [`te_model_execute_on_device`] does not fail for them.
///
/// # Safety
///
/// `model`, `inputs` and `error` as for [`te_model_resolve`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_check_on_device(
    model: *const te_model,
    inputs: *const te_descriptor,
    input_count: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        model.check_no_loop()?;
        // SAFETY: guaranteed by the caller.
        let types = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            // SAFETY: guaranteed by the caller.
            .map(|input| unsafe { descriptor(input) })
            .collect::<Result<Vec<_>, _>>()?;
        let inputs = types.iter().map(|descriptor| TensorBatch {
            descriptor: descriptor.clone(),
            data: BufferView::from_slice::<f32>(&[]),
            rows: 2,
            is_constant: false,
        });
        let bound = model.bind(|_, shared| shared.clone(), inputs.collect())?;
        let resolved = model.resolve(types)?;
        check_graph_on_device(&resolved, &bound)
    });
    // SAFETY: guaranteed by the caller.
    unsafe { report(&outcome, error) }
}

fn check_on_device(
    name: &str,
    descriptor: &TensorDescriptor,
    data: *const c_void,
    byte_len: u64,
    rows: u64,
) -> Result<(), TensorError> {
    if descriptor.byte_size(size(rows)?)? != size(byte_len)? {
        return Err(TensorError::new(
            ErrorCode::InvalidBuffer,
            format!("{name} has {byte_len} bytes, not those of {rows} rows"),
        ));
    }
    if byte_len != 0 && data.is_null() {
        return Err(null(name));
    }
    Ok(())
}

/// Frees a model.
///
/// # Safety
///
/// `model` must be null or a loaded model that is not released yet and that
/// no other call is using.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_release(model: *mut te_model) {
    if !model.is_null() {
        // SAFETY: `te_model_load` made it with `Box::into_raw`, and the
        // caller releases it once.
        drop(unsafe { Box::from_raw(model) });
    }
}

/// # Safety
///
/// `data` must be null or point to `len` readable values for all of `'a`.
pub(crate) unsafe fn array<'a, T>(
    data: *const T,
    len: u64,
    name: &str,
) -> Result<&'a [T], TensorError> {
    if len == 0 {
        Ok(&[])
    } else if data.is_null() {
        Err(null(name))
    } else {
        // SAFETY: not null, and guaranteed by the caller.
        Ok(unsafe { slice::from_raw_parts(data, size(len)?) })
    }
}

pub(crate) fn null(name: &str) -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, format!("{name} is null"))
}

/// The cache_key that a caller gave a constant input, if any.
///
/// # Safety
///
/// If `batch.cache_key` is not null, it points to 16 readable bytes.
unsafe fn cache_key(batch: &te_batch) -> Option<[u8; 16]> {
    if batch.cache_key.is_null() {
        return None;
    }
    // SAFETY: guaranteed by the caller.
    Some(unsafe { std::ptr::read_unaligned(batch.cache_key.cast::<[u8; 16]>()) })
}

/// A 128-bit cache_key that is unlikely to repeat in this process. Each half
/// hashes a counter with a random key from the operating system.
fn random_cache_key() -> [u8; 16] {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let half = |tag: u8| {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(counter);
        hasher.write_u8(tag);
        hasher.finish().to_le_bytes()
    };
    let mut cache_key = [0u8; 16];
    cache_key[..8].copy_from_slice(&half(0));
    cache_key[8..].copy_from_slice(&half(1));
    cache_key
}
