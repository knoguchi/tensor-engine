//! C bindings for the Granite CUDA continuous batch.
//!
//! See `include/tensor_engine_llm.h` for the ABI contract.
#![allow(non_camel_case_types)]

use crate::{ContinuousBatch, GraniteQ8};
use std::{
    ffi::c_char,
    mem::size_of,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::Arc,
};
use tensor_engine_core::{ErrorCode, TensorError};
use tensor_engine_cuda::Device;

pub struct te_llm_granite(Arc<GraniteQ8>);

pub struct te_llm_batch {
    // Drop GPU state before the immutable model data it borrows.
    batch: ContinuousBatch<'static>,
    _model: Arc<GraniteQ8>,
}

#[repr(C)]
pub struct te_llm_error {
    message: [c_char; 256],
}

#[repr(C)]
pub struct te_llm_token {
    pub id: u64,
    pub token: u32,
    pub finished: u8,
    reserved: [u8; 3],
}

#[repr(C)]
pub struct te_llm_batch_stats {
    pub active_requests: usize,
    pub active_pages: usize,
    pub idle_pages: usize,
    pub peak_active_pages: usize,
    pub reused_pages: usize,
    pub page_bytes: usize,
}

fn invalid(message: &str) -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, message)
}

fn check_out<T>(out: *mut T) -> Result<(), TensorError> {
    if out.is_null() || !out.is_aligned() {
        return Err(invalid("missing or unaligned output"));
    }
    Ok(())
}

unsafe fn input<'a, T>(data: *const T, len: usize) -> Result<&'a [T], TensorError> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || !data.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("invalid input pointer or length"));
    }
    // SAFETY: the caller supplies one initialized allocation for the call.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

fn call(error: *mut te_llm_error, f: impl FnOnce() -> Result<(), TensorError>) -> u32 {
    let failure = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => TensorError::new(ErrorCode::Internal, "continuous batch panicked"),
    };
    if !error.is_null() {
        let text = failure.to_string();
        let mut end = text.len().min(255);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let mut message = [0; 256];
        for (c, &b) in message.iter_mut().zip(&text.as_bytes()[..end]) {
            *c = b as c_char;
        }
        // SAFETY: each ABI caller supplies writable, disjoint error storage.
        unsafe { error.write(te_llm_error { message }) };
    }
    failure.code() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn te_llm_abi_version() -> u32 {
    1
}

/// # Safety
/// Input buffers and outputs follow the layout, lifetime and aliasing rules
/// in the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_granite_load(
    metadata: *const c_char,
    metadata_len: usize,
    weights: *const u8,
    weights_len: usize,
    out: *mut *mut te_llm_granite,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(out)?;
        // SAFETY: the caller supplies initialized metadata bytes.
        let metadata = unsafe { input(metadata.cast::<u8>(), metadata_len)? };
        // SAFETY: the caller supplies initialized weight bytes.
        let weights = unsafe { input(weights, weights_len)? };
        let metadata = std::str::from_utf8(metadata).map_err(|e| invalid(&e.to_string()))?;
        let model = GraniteQ8::read(metadata, weights)
            .map_err(|e| TensorError::new(ErrorCode::InvalidGraph, e.to_string()))?;
        // SAFETY: out points to writable handle storage.
        unsafe { out.write(Box::into_raw(Box::new(te_llm_granite(Arc::new(model))))) };
        Ok(())
    })
}

/// # Safety
/// A non-null handle must be live and exclusively owned by the caller.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_granite_release(model: *mut te_llm_granite) {
    if !model.is_null() {
        // SAFETY: release takes back ownership of the original Box once.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(model) })));
    }
}

/// # Safety
/// A non-null model must be a live handle. Output pointers follow the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_create(
    model: *const te_llm_granite,
    ordinal: u32,
    budget: usize,
    slots: usize,
    chunk: usize,
    max_pages: usize,
    out: *mut *mut te_llm_batch,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(out)?;
        // SAFETY: a non-null model handle remains live throughout creation.
        let model = unsafe { model.as_ref() }.ok_or_else(|| invalid("missing model"))?;
        let owner = model.0.clone();
        let device = Device::with_ordinal(ordinal as usize)?;
        // SAFETY: Arc keeps this immutable allocation stable. The owning
        // Arc is stored in the handle and is dropped after its batch.
        let borrowed: &'static GraniteQ8 = unsafe { &*Arc::as_ptr(&owner) };
        let batch = borrowed.continuous_batch(&device, budget, slots, chunk, max_pages)?;
        // SAFETY: out points to writable handle storage.
        unsafe {
            out.write(Box::into_raw(Box::new(te_llm_batch {
                batch,
                _model: owner,
            })))
        };
        Ok(())
    })
}

/// # Safety
/// A non-null handle must be live, owned by the caller and idle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_release(batch: *mut te_llm_batch) {
    if !batch.is_null() {
        // SAFETY: release takes back ownership of the original Box once.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(batch) })));
    }
}

/// # Safety
/// A non-null batch must be live and exclusively accessible for this call.
/// Input and output pointers follow the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_submit(
    batch: *mut te_llm_batch,
    prompt: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    eos: u32,
    id: *mut u64,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(id)?;
        // SAFETY: the caller supplies exclusive access to the live handle.
        let batch = unsafe { batch.as_mut() }.ok_or_else(|| invalid("missing batch"))?;
        // SAFETY: the caller supplies initialized prompt IDs for this call.
        let prompt = unsafe { input(prompt, prompt_len)? };
        let eos = (eos != u32::MAX).then_some(eos);
        let request = batch.batch.submit(prompt, max_new_tokens, eos)?;
        // SAFETY: id points to writable request ID storage.
        unsafe { id.write(request) };
        Ok(())
    })
}

/// # Safety
/// A non-null batch must be live and exclusively accessible for this call.
/// Output pointers follow the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_step(
    batch: *mut te_llm_batch,
    events: *mut te_llm_token,
    capacity: usize,
    count: *mut usize,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(count)?;
        // SAFETY: the caller supplies exclusive access to the live handle.
        let batch = unsafe { batch.as_mut() }.ok_or_else(|| invalid("missing batch"))?;
        if capacity < batch.batch.active() {
            return Err(invalid(
                "event capacity is smaller than the active request count",
            ));
        }
        if capacity != 0 {
            check_out(events)?;
        }
        let tokens = batch.batch.step()?;
        let len = tokens.len();
        for (i, token) in tokens.into_iter().enumerate() {
            // SAFETY: each active request produces at most one event, and capacity covers them all.
            unsafe {
                events.add(i).write(te_llm_token {
                    id: token.id,
                    token: token.token,
                    finished: u8::from(token.finished),
                    reserved: [0; 3],
                })
            };
        }
        // SAFETY: count points to writable length storage.
        unsafe { count.write(len) };
        Ok(())
    })
}

/// # Safety
/// A non-null batch must be live and exclusively accessible for this call.
/// Output pointers follow the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_cancel(
    batch: *mut te_llm_batch,
    id: u64,
    removed: *mut u8,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(removed)?;
        // SAFETY: the caller supplies exclusive access to the live handle.
        let batch = unsafe { batch.as_mut() }.ok_or_else(|| invalid("missing batch"))?;
        // SAFETY: removed points to one writable byte.
        unsafe { removed.write(u8::from(batch.batch.cancel(id))) };
        Ok(())
    })
}

/// # Safety
/// A non-null batch must be live and idle. Output pointers follow the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn te_llm_batch_get_stats(
    batch: *const te_llm_batch,
    out: *mut te_llm_batch_stats,
    error: *mut te_llm_error,
) -> u32 {
    call(error, || {
        check_out(out)?;
        // SAFETY: a non-null batch handle remains live and idle for this call.
        let batch = unsafe { batch.as_ref() }.ok_or_else(|| invalid("missing batch"))?;
        let pages = batch.batch.page_stats();
        // SAFETY: out points to writable statistics storage.
        unsafe {
            out.write(te_llm_batch_stats {
                active_requests: batch.batch.active(),
                active_pages: pages.active,
                idle_pages: pages.free,
                peak_active_pages: pages.peak_active,
                reused_pages: pages.reused,
                page_bytes: pages.page_bytes,
            })
        };
        Ok(())
    })
}
