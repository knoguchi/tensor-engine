//! Deferred copies from immutable results in shared storage. The GPU runs
//! independently after commit. Use that interval for CPU copies before
//! waiting for completion. The queue holds only weak references.
use crate::GraphBuffer;
use std::sync::{Arc, Mutex, Weak};
use tensor_engine_core::{ErrorCode, TensorError};

pub(super) type Request = Mutex<Option<Copy>>;
pub(super) struct Copy {
    source: Arc<GraphBuffer>,
    destination: *mut u8,
    len: usize,
}

// SAFETY: read_async requires exclusive access to the destination across
// threads. The source is retained, immutable and has finished GPU writes.
// Command submission and fence consumption serialize on the request mutex.
unsafe impl Send for Copy {}

/// A completion fence. Waiting or dropping the fence drains the copy even
/// if no further commands were submitted.
#[must_use]
pub struct Readback(Arc<Request>);

fn complete(request: &Request) {
    let mut guard = request.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(copy) = guard.take() {
        // SAFETY: the submitter guarantees exclusive access up to the
        // fence. The mutex stays held until the entire copy is complete.
        let dst = unsafe { std::slice::from_raw_parts_mut(copy.destination, copy.len) };
        // SAFETY: only completed immutable results can be submitted.
        unsafe { copy.source.read_completed(dst) }.expect("checked readback length");
    }
}

impl Drop for Readback {
    fn drop(&mut self) {
        complete(&self.0);
    }
}

impl Readback {
    pub fn wait(self) {
        drop(self);
    }
}

#[derive(Default)]
pub(super) struct Transfers {
    pending: Vec<Weak<Request>>,
    next_sweep: usize,
}

impl Transfers {
    pub fn submit(&mut self, fence: &Readback) {
        // Avoid a quadratic scan when many fences stay live. Reclaim
        // abandoned entries after at least as many new submissions as
        // surviving entries, even if the queue has not drained yet.
        if self.pending.len() >= self.next_sweep && !self.pending.is_empty() {
            self.pending.retain(|w| w.strong_count() != 0);
            self.next_sweep = self.pending.len().max(1) * 2;
        }
        self.pending.push(Arc::downgrade(&fence.0));
    }

    pub fn drain(self, before_first: impl FnOnce()) {
        let mut live = self.pending.into_iter().filter_map(|w| w.upgrade());
        if let Some(first) = live.next() {
            before_first();
            complete(&first);
            for request in live {
                complete(&request);
            }
        }
    }
}

impl GraphBuffer {
    /// Schedule a host copy alongside subsequent commands on this device.
    ///
    /// # Safety
    /// The source must be a completed immutable result. The initialized
    /// destination must remain allocated, writable by the queue's thread
    /// and otherwise untouched until the returned fence is waited or dropped.
    pub unsafe fn read_async(self: &Arc<Self>, dst: &mut [u8]) -> Result<Readback, TensorError> {
        if dst.len() != self.len {
            return Err(crate::error(
                ErrorCode::InvalidBuffer,
                "invalid Metal graph download",
            ));
        }
        let fence = Readback(Arc::new(Mutex::new(Some(Copy {
            source: self.clone(),
            destination: dst.as_mut_ptr(),
            len: dst.len(),
        }))));
        self.pool.schedule(&fence);
        Ok(fence)
    }
}
