//! FIFO admission for host-in, host-out calls on a single shared device.
use super::*;
use std::sync::{Condvar, Mutex};

/// One logical memory limit per device, shared by reference across sessions.
/// Includes runtime-managed buffers only. Leave headroom for driver allocations.
pub struct SharedDeviceBudget {
    capacity: usize,
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    next: u64,
    serving: u64,
    used: usize,
    peak: usize,
}

/// Admission statistics for a completed call.
#[derive(Debug, Clone, Copy)]
pub struct Admission {
    pub bytes: usize,
    /// Zero if the request never had to queue.
    pub waited: Duration,
}

struct Lease<'a> {
    pool: &'a SharedDeviceBudget,
    admission: Admission,
}

impl SharedDeviceBudget {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::default(),
            changed: Condvar::new(),
        }
    }

    /// Current and peak simultaneous reservations in bytes.
    pub fn usage(&self) -> (usize, usize) {
        let s = self.state.lock().unwrap();
        (s.used, s.peak)
    }

    fn acquire(&self, bytes: usize) -> Result<Lease<'_>, TensorError> {
        if bytes > self.capacity {
            return Err(TensorError::new(
                ErrorCode::ResourceExhausted,
                "session budget exceeds shared device capacity",
            ));
        }
        let mut s = self.state.lock().unwrap();
        let ticket = s.next;
        s.next = s.next.wrapping_add(1);
        let mut start = None;
        while ticket != s.serving || bytes > self.capacity - s.used {
            start.get_or_insert_with(Instant::now);
            s = self.changed.wait(s).unwrap();
        }
        s.used += bytes;
        s.peak = s.peak.max(s.used);
        s.serving = s.serving.wrapping_add(1);
        // The following ticket may also fit before this call returns.
        self.changed.notify_all();
        Ok(Lease {
            pool: self,
            admission: Admission {
                bytes,
                waited: start.map_or(Duration::ZERO, |t| t.elapsed()),
            },
        })
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.pool.state.lock().unwrap().used -= self.admission.bytes;
        self.pool.changed.notify_all();
    }
}

struct ScopedCache<'a, 'd, D: Device>(&'a mut DeviceSession<'d, D>);

impl<D: Device> Drop for ScopedCache<'_, '_, D> {
    fn drop(&mut self) {
        self.0.cache.weights.clear();
        self.0.cache.bytes = 0;
    }
}

impl<D: Device> DeviceSession<'_, D> {
    /// Like [Self::execute], reserving the full effective session budget until
    /// completion. A request larger than the pool fails without waiting.
    /// Start with an empty device cache. CPU workers and panels survive calls,
    /// but device weights cannot outlive the reservation. Do not hold external
    /// locks needed by other sessions while waiting for admission.
    pub fn execute_shared(
        &mut self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        cache_keys: &[Option<[u8; 16]>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
        pool: &SharedDeviceBudget,
    ) -> Result<Admission, TensorError> {
        if self.cached_bytes() != 0 {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "clear retained device weights before shared execution",
            ));
        }
        let bytes = budget.min(self.budget_limit);
        if bytes == 0 {
            self.execute(graph, inputs, cache_keys, outputs, 0)?;
            return Ok(Admission {
                bytes,
                waited: Duration::ZERO,
            });
        }
        let lease = pool.acquire(bytes)?;
        let scoped = ScopedCache(self);
        let result = scoped.0.execute(graph, inputs, cache_keys, outputs, bytes);
        // Profiled calls normally drain per operation. Fence failed submissions too.
        if scoped.0.profile.is_some() {
            result.and(scoped.0.device.finish())?;
        } else {
            result?;
        }
        Ok(lease.admission)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_and_reuse() {
        let pool = SharedDeviceBudget::new(10);
        assert!(pool.acquire(11).is_err());
        let first = pool.acquire(6).unwrap();
        let second = pool.acquire(4).unwrap();
        assert_eq!(pool.usage(), (10, 10));
        drop(second);
        std::thread::scope(|scope| {
            let large = scope.spawn(|| pool.acquire(10).unwrap());
            let wait_for = |ticket| {
                let start = Instant::now();
                while pool.state.lock().unwrap().next != ticket {
                    assert!(start.elapsed() < Duration::from_secs(5));
                    std::thread::yield_now();
                }
            };
            wait_for(3);
            let small = scope.spawn(|| pool.acquire(1).unwrap());
            wait_for(4);
            assert_eq!(pool.usage(), (6, 10));
            drop(first);
            let lease = large.join().unwrap();
            assert!(!lease.admission.waited.is_zero());
            assert_eq!(pool.usage(), (10, 10));
            drop(lease);
            drop(small.join().unwrap());
        });
        assert_eq!(pool.usage(), (0, 10));
    }
}
