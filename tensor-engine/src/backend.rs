//! Explicit host-buffer calls to the selected backend. Both entry points
//! use cold sessions so inspection cannot evict another model's weights.
use crate::{
    catch, descriptor, input, lock_device, measure,
    model::{array, null},
    output_batch, report, size, te_batch, te_batch_output, te_error, te_model,
};
use tensor_engine_core::{BufferView, ErrorCode, TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_runtime::{BackendStep, DeviceResources, Fallback};

#[repr(C)]
pub struct te_backend_report {
    pub steps: u64,
    pub cpu_steps: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
    pub peak_bytes: u64,
}
#[repr(C)]
pub struct te_backend_step {
    pub node: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
    pub input_dtype: u32,
    pub dtype: u32,
    pub fallback: u32,
    pub fused: u32,
    pub op: [u8; 32],
}

struct Inspection {
    steps: Vec<BackendStep>,
    resources: DeviceResources,
}

fn inspect(
    model: &te_model,
    inputs: Vec<TensorBatch<'_>>,
    rows: usize,
    budget: u64,
    run: Option<(&mut [TensorBatchOutput<'_>], bool)>,
) -> Result<Inspection, TensorError> {
    model.check_no_loop()?;
    let graph = model.resolve(inputs.iter().map(|i| i.descriptor.clone()).collect())?;
    let bound = model.bind(|_, x| TensorBatch { rows, ..x.clone() }, inputs)?;
    let mut device = lock_device();
    let gpu = device.as_mut().ok_or_else(|| {
        TensorError::new(
            ErrorCode::ResourceExhausted,
            "no GPU selected for backend inspection",
        )
    })?;
    #[cfg(any(
        all(feature = "metal", target_os = "macos"),
        all(any(feature = "cuda", feature = "rocm"), target_os = "linux")
    ))]
    {
        gpu.with_backend(&graph, rows, |session, available| {
            let mut plan =
                session.prepare_backend(&graph, &bound, rows, available.min(size(budget)?))?;
            if let Some((outputs, strict)) = run {
                plan.execute(&bound, outputs, strict)?;
            }
            Ok(Inspection {
                resources: plan.resources(),
                steps: plan.into_steps(),
            })
        })
    }
    #[cfg(not(any(
        all(feature = "metal", target_os = "macos"),
        all(any(feature = "cuda", feature = "rocm"), target_os = "linux")
    )))]
    {
        let _ = (graph, bound, run, budget);
        match *gpu {}
    }
}

/// Inspect host-batch execution without reading payloads.
///
/// # Safety
/// Model, input descriptors and shapes must be readable for this call.
/// Summary and error must be writable and distinct. A non-null steps
/// pointer must have space for capacity records and alias no other argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_preflight(
    model: *const te_model,
    inputs: *const te_batch,
    input_count: u64,
    rows: u64,
    budget: u64,
    summary: *mut te_backend_report,
    steps: *mut te_backend_step,
    capacity: u64,
    error: *mut te_error,
) -> i32 {
    let outcome = catch(|| {
        if summary.is_null() {
            return Err(null("summary"));
        }
        // SAFETY: guaranteed by the caller.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        // SAFETY: only the batch headers and shapes are accessed.
        let inputs = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            .map(|b| {
                Ok(TensorBatch {
                    // SAFETY: the descriptor shape is readable.
                    descriptor: unsafe { descriptor(&b.descriptor)? },
                    rows: size(b.rows)?,
                    is_constant: b.is_constant != 0,
                    data: BufferView::from_slice::<u8>(&[]),
                })
            })
            .collect::<Result<Vec<_>, TensorError>>()?;
        let plan = inspect(model, inputs, size(rows)?, budget, None)?;
        let count = plan.steps.len() as u64;
        if !steps.is_null() && capacity < count {
            return Err(TensorError::new(
                ErrorCode::OutputMismatch,
                "backend step array too short",
            ));
        }
        let info = te_backend_report {
            steps: count,
            cpu_steps: plan.steps.iter().filter(|s| s.fallback.is_some()).count() as u64,
            upload_bytes: plan.resources.uploaded_bytes as u64,
            download_bytes: plan.resources.downloaded_bytes as u64,
            peak_bytes: plan.resources.peak_bytes as u64,
        };
        if !steps.is_null() {
            for (i, s) in plan.steps.iter().enumerate() {
                let mut op = [0u8; 32];
                let len = s.operator.len().min(op.len() - 1);
                op[..len].copy_from_slice(&s.operator.as_bytes()[..len]);
                let step = te_backend_step {
                    node: s.id.index() as u64,
                    upload_bytes: s.uploaded as u64,
                    download_bytes: s.downloaded as u64,
                    input_dtype: s.input_dtype.map_or(0, |d| d as u32),
                    dtype: s.dtype as u32,
                    fallback: match s.fallback {
                        None => 0,
                        Some(Fallback::Unsupported) => 1,
                        Some(Fallback::Budget) => 2,
                    },
                    fused: u32::from(s.fused.is_some()),
                    op,
                };
                // SAFETY: capacity checked above.
                unsafe { steps.add(i).write(step) };
            }
        }
        // SAFETY: non-null caller-owned summary.
        unsafe { summary.write(info) };
        Ok(())
    });
    // SAFETY: caller-provided diagnostic or null.
    unsafe { report(&outcome, error) }
}

/// Execute a fresh inspection under the same device lock.
///
/// # Safety
/// Same pointer and ownership contract as [crate::te_model_execute].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_model_execute_checked(
    model: *const te_model,
    inputs: *const te_batch,
    input_count: u64,
    outputs: *const te_batch_output,
    output_count: u64,
    budget: u64,
    require_device: u8,
    error: *mut te_error,
) -> i32 {
    let outcome = measure(|| {
        // SAFETY: the caller supplies live model and batch buffers.
        let model = unsafe { model.as_ref() }.ok_or_else(|| null("model"))?;
        // SAFETY: input storage stays readable through this call.
        let inputs = unsafe { array(inputs, input_count, "inputs")? }
            .iter()
            .map(|b| {
                // SAFETY: same as te_model_execute.
                unsafe { input(b) }
            })
            .collect::<Result<Vec<_>, _>>()?;
        // SAFETY: each output has its own exclusive destination.
        let mut outputs = unsafe { array(outputs, output_count, "outputs")? }
            .iter()
            .map(|b| {
                // SAFETY: same as te_model_execute.
                unsafe { output_batch(b) }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rows = outputs.first().map_or(0, |o| o.rows);
        inspect(
            model,
            inputs,
            rows,
            budget,
            Some((&mut outputs, require_device != 0)),
        )?;
        Ok(())
    });
    // SAFETY: caller-provided diagnostic or null.
    unsafe { report(&outcome, error) }
}
