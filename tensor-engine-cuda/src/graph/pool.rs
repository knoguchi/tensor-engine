//! Exact-size, stream-local recycling for resident pipelines.
//! GraphBuffer::values exposes the entire slice, so a larger size class
//! would also expose a stale tail to kernels that infer dimensions from it.
use super::{CudaSlice, CudaStream, GraphBuffer, Storage, TensorError};
#[cfg(not(te_rocm))]
use cudarc::driver::DevicePtrMut;
use std::sync::{Arc, Mutex, Weak};
use tensor_engine_runtime::ResidentPoolStats;

#[derive(Default)]
pub(crate) struct Pool(Arc<Mutex<Memory>>);

// Each slot is a preference, never a reference to a live allocation.
// Only the final owner can put an allocation back on this free list.
type Slot = Option<(u64, usize)>;
pub(super) struct Lease(Weak<Mutex<Memory>>, Slot);
struct Idle {
    words: CudaSlice<f32>,
    slot: Slot,
}

#[derive(Default)]
struct Memory {
    // Ascending capacity. Pop the largest idle allocation under pressure.
    free: Vec<Idle>,
    limit: usize,
    stats: ResidentPoolStats,
}

impl Memory {
    fn trim(&mut self, incoming: usize) {
        while self.stats.reserved_bytes > self.limit.saturating_sub(incoming) {
            let Some(Idle { words, .. }) = self.free.pop() else {
                break;
            };
            self.stats.free_bytes -= words.num_bytes();
            self.stats.reserved_bytes -= words.num_bytes();
            crate::prepare_to_free(words.stream());
        }
    }
}

impl Pool {
    pub(super) fn set_limit(&self, limit: Option<usize>) {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // An unlimited logical budget restores driver-only recycling.
        m.limit = limit.unwrap_or(0);
        m.trim(0);
    }

    pub(super) fn stats(&self) -> ResidentPoolStats {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stats
    }

    pub(super) fn allocate(
        &self,
        stream: &Arc<CudaStream>,
        bytes: usize,
    ) -> Result<GraphBuffer, TensorError> {
        self.allocate_slot(stream, bytes, None)
    }

    pub(crate) fn allocate_slot(
        &self,
        stream: &Arc<CudaStream>,
        bytes: usize,
        slot: Slot,
    ) -> Result<GraphBuffer, TensorError> {
        let size = bytes.div_ceil(4).max(1).checked_mul(4).ok_or_else(|| {
            super::error(
                super::ErrorCode::SizeOverflow,
                "resident buffer size overflow",
            )
        })?;
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let end = m.free.partition_point(|b| b.words.num_bytes() <= size);
        let mut buffer = if end > 0 && m.free[end - 1].words.num_bytes() == size {
            // A hit skips stream.alloc, including its context binding.
            stream
                .context()
                .bind_to_thread()
                .map_err(|e| super::driver_error("bind resident buffer context", &e))?;
            // Prefer the previous binding, then a general scratch buffer.
            // Unrelated operations can still reclaim idle slots under pressure.
            let first = m.free[..end].partition_point(|b| b.words.num_bytes() < size);
            let candidates = &m.free[first..end];
            let index = slot
                .and_then(|id| candidates.iter().rposition(|b| b.slot == Some(id)))
                .or_else(|| candidates.iter().rposition(|b| b.slot.is_none()))
                .map_or(end - 1, |i| first + i);
            let words = m.free.remove(index).words;
            debug_assert!(Arc::ptr_eq(words.stream(), stream));
            // Re-establish exclusive stream access even for raw-address
            // kernels. CUDA waits on prior tracked reads without a host wait.
            #[cfg(not(te_rocm))]
            let words = {
                let mut words = words;
                drop(words.device_ptr_mut(stream));
                words
            };
            m.stats.free_bytes -= size;
            m.stats.reuses += 1;
            // A new logical owner needs a fresh storage identity.
            GraphBuffer::from_values(words)
        } else {
            m.trim(size);
            let new = GraphBuffer::uninit(stream, bytes)?;
            m.stats.allocations += 1;
            m.stats.reserved_bytes += size;
            m.stats.peak_reserved_bytes = m.stats.peak_reserved_bytes.max(m.stats.reserved_bytes);
            new
        };
        buffer.bytes = bytes;
        buffer.storage = Storage::Pooled(Lease(Arc::downgrade(&self.0), slot));
        Ok(buffer)
    }
}

impl Lease {
    pub(super) fn release(&self, words: CudaSlice<f32>, reusable: bool) {
        // A result may outlive the device. It must not keep idle buffers alive.
        let Some(pool) = self.0.upgrade() else { return };
        let mut m = pool.lock().unwrap_or_else(|e| e.into_inner());
        if !reusable || m.stats.reserved_bytes > m.limit {
            m.stats.reserved_bytes -= words.num_bytes();
            return;
        }
        // Only the last owner reaches here. Earlier GPU users are ordered
        // on this same stream, and Drop fenced any independent readback.
        let end = m
            .free
            .partition_point(|b| b.words.num_bytes() <= words.num_bytes());
        m.stats.free_bytes += words.num_bytes();
        m.free.insert(
            end,
            Idle {
                words,
                slot: self.1,
            },
        );
    }
}
