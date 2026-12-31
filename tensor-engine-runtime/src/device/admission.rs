//! FIFO admission for host-in, host-out calls on a single shared device.
use super::*;
use crate::{DeviceBudgets, DeviceLease};

/// One logical memory limit per device, shared by reference across sessions.
/// Includes runtime-managed buffers only. Leave headroom for driver allocations.
pub struct SharedDeviceBudget {
    pool: DeviceBudgets,
    id: usize,
}

/// Admission statistics for a completed call.
#[derive(Debug, Clone, Copy)]
pub struct Admission {
    pub bytes: usize,
    /// Zero if the request never had to queue.
    pub waited: Duration,
}

impl SharedDeviceBudget {
    pub fn new(capacity: usize) -> Self {
        Self {
            pool: DeviceBudgets::new(&[(0, capacity)]).unwrap(),
            id: 0,
        }
    }

    /// Charge the same device account as existing multi-device owners.
    pub fn from_pool(pool: &DeviceBudgets, id: usize) -> Result<Self, TensorError> {
        pool.usage(id)?;
        Ok(Self {
            pool: pool.clone(),
            id,
        })
    }

    /// Current and peak reservations, including other owners in the pool.
    pub fn usage(&self) -> (usize, usize) {
        let d = self.pool.usage(self.id).unwrap();
        (d.reserved, d.peak)
    }

    fn acquire(&self, bytes: usize) -> Result<(DeviceLease, Duration), TensorError> {
        self.pool.reserve_fifo(self.id, bytes)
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
        let (_lease, waited) = pool.acquire(bytes)?;
        let scoped = ScopedCache(self);
        let result = scoped.0.execute(graph, inputs, cache_keys, outputs, bytes);
        // Profiled calls normally drain per operation. Fence failed submissions too.
        if scoped.0.profile.is_some() {
            result.and(scoped.0.device.finish())?;
        } else {
            result?;
        }
        Ok(Admission { bytes, waited })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_and_reuse() {
        let owners = DeviceBudgets::new(&[(0, 10), (1, 20)]).unwrap();
        let pool = SharedDeviceBudget::from_pool(&owners, 0).unwrap();
        assert!(pool.acquire(11).is_err());
        let first = owners.reserve(&[(0, 6), (1, 10)]).unwrap();
        let second = pool.acquire(4).unwrap();
        assert_eq!(pool.usage(), (10, 10));
        drop(second);
        std::thread::scope(|scope| {
            let large = scope.spawn(|| pool.acquire(10).unwrap());
            let wait_for = |ticket| {
                let start = Instant::now();
                while pool.pool.issued(0) != ticket {
                    assert!(start.elapsed() < Duration::from_secs(5));
                    std::thread::yield_now();
                }
            };
            wait_for(2);
            assert!(owners.reserve(&[(0, 1), (1, 1)]).is_err());
            assert_eq!(owners.usage(1).unwrap().reserved, 10);
            drop(owners.reserve(&[(1, 10)]).unwrap());
            let small = scope.spawn(|| pool.acquire(1).unwrap());
            wait_for(3);
            assert_eq!(pool.usage(), (6, 10));
            drop(first);
            let lease = large.join().unwrap();
            assert!(!lease.1.is_zero());
            assert_eq!(pool.usage(), (10, 10));
            drop(lease);
            drop(small.join().unwrap());
        });
        assert_eq!(pool.usage(), (0, 10));
    }
}
