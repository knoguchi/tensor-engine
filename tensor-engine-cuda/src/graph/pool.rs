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

// Each physical allocation keeps its original rank across leases.
// The rank is never used to identify contents or bypass ownership checks.
pub(super) struct Lease(Weak<Mutex<Memory>>, u64);
struct Idle {
    words: CudaSlice<f32>,
    rank: u64,
}

#[derive(Default)]
struct Memory {
    // Ascending capacity. Pop the largest idle allocation under pressure.
    free: Vec<Idle>,
    stable: bool,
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
    // Repeated schedules should obtain the same addresses even when the
    // preceding region returned equal-sized outputs in a different order.
    #[cfg(not(te_rocm))]
    pub(crate) fn prefer_stable_order(&self) {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !m.stable {
            m.stable = true;
            m.free
                .sort_unstable_by_key(|b| (b.words.num_bytes(), std::cmp::Reverse(b.rank)));
        }
    }

    pub(super) fn set_limit(&self, limit: Option<usize>) {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // An unlimited logical budget restores driver-only recycling.
        m.limit = limit.unwrap_or(0);
        m.trim(0);
    }

    pub(super) fn stats(&self) -> ResidentPoolStats {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stats
    }

    pub(crate) fn allocate(
        &self,
        stream: &Arc<CudaStream>,
        bytes: usize,
    ) -> Result<GraphBuffer, TensorError> {
        let size = bytes.div_ceil(4).max(1).checked_mul(4).ok_or_else(|| {
            super::error(
                super::ErrorCode::SizeOverflow,
                "resident buffer size overflow",
            )
        })?;
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let end = m.free.partition_point(|b| b.words.num_bytes() <= size);
        let (mut buffer, rank) = if end > 0 && m.free[end - 1].words.num_bytes() == size {
            // A hit skips stream.alloc, including its context binding.
            stream
                .context()
                .bind_to_thread()
                .map_err(|e| super::driver_error("bind resident buffer context", &e))?;
            let Idle { words, rank } = m.free.remove(end - 1);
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
            (GraphBuffer::from_values(words), rank)
        } else {
            m.trim(size);
            let new = GraphBuffer::uninit(stream, bytes)?;
            m.stats.allocations += 1;
            m.stats.reserved_bytes += size;
            m.stats.peak_reserved_bytes = m.stats.peak_reserved_bytes.max(m.stats.reserved_bytes);
            (new, m.stats.allocations)
        };
        buffer.bytes = bytes;
        buffer.storage = Storage::Pooled(Lease(Arc::downgrade(&self.0), rank));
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
        let end = m.free.partition_point(|b| {
            b.words.num_bytes() < words.num_bytes()
                || (b.words.num_bytes() == words.num_bytes() && (!m.stable || b.rank >= self.1))
        });
        m.stats.free_bytes += words.num_bytes();
        m.free.insert(
            end,
            Idle {
                words,
                rank: self.1,
            },
        );
    }
}
