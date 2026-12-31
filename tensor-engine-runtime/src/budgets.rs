//! Atomic admission across a caller-defined set of physical devices.
use std::{
    collections::BTreeMap,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};
use tensor_engine_core::{ErrorCode, TensorError};

/// Logical reservations, including capacity promised but not yet allocated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceUsage {
    pub limit: usize,
    pub reserved: usize,
    pub peak: usize,
}

/// Clones share limits. Use the same handle for all cooperating sessions.
/// IDs must be stable and unique in this pool, e.g. CUDA device ordinals.
#[derive(Clone, Debug)]
pub struct DeviceBudgets(Arc<Accounts>);

#[derive(Debug)]
struct Accounts {
    devices: Mutex<BTreeMap<usize, Account>>,
    wake: Condvar,
}

#[derive(Default, Debug)]
struct Account {
    usage: DeviceUsage,
    next: u64,
    serving: u64,
}

/// Exclusive ownership of a set of byte reservations. Store this after the
/// resources it covers so their destructors run before capacity is returned.
#[must_use]
#[derive(Debug)]
pub struct DeviceLease {
    pool: DeviceBudgets,
    charges: BTreeMap<usize, usize>,
}

fn invalid() -> TensorError {
    TensorError::new(ErrorCode::InvalidBuffer, "unknown or duplicate device ID")
}
fn exhausted() -> TensorError {
    TensorError::new(
        ErrorCode::ResourceExhausted,
        "device memory budget exceeded",
    )
}

impl DeviceBudgets {
    pub fn new(limits: &[(usize, usize)]) -> Result<Self, TensorError> {
        let mut devices = BTreeMap::new();
        for &(id, limit) in limits {
            if devices
                .insert(
                    id,
                    Account {
                        usage: DeviceUsage {
                            limit,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .is_some()
            {
                return Err(invalid());
            }
        }
        Ok(Self(Arc::new(Accounts {
            devices: Mutex::new(devices),
            wake: Condvar::new(),
        })))
    }

    pub fn usage(&self, id: usize) -> Result<DeviceUsage, TensorError> {
        self.0
            .devices
            .lock()
            .unwrap()
            .get(&id)
            .map(|a| a.usage)
            .ok_or_else(invalid)
    }

    // Wait only for a single device. Atomic group reservations remain
    // nonblocking and never jump ahead of a queued session.
    pub(crate) fn reserve_fifo(
        &self,
        id: usize,
        bytes: usize,
    ) -> Result<(DeviceLease, Duration), TensorError> {
        let mut devices = self.0.devices.lock().unwrap();
        let account = devices.get_mut(&id).ok_or_else(invalid)?;
        if bytes > account.usage.limit {
            return Err(exhausted());
        }
        let ticket = account.next;
        account.next = account.next.wrapping_add(1);
        let mut start = None;
        loop {
            let a = devices.get_mut(&id).unwrap();
            if ticket == a.serving && bytes <= a.usage.limit - a.usage.reserved {
                a.usage.reserved += bytes;
                a.usage.peak = a.usage.peak.max(a.usage.reserved);
                a.serving = a.serving.wrapping_add(1);
                self.0.wake.notify_all();
                break;
            }
            start.get_or_insert_with(Instant::now);
            devices = self.0.wake.wait(devices).unwrap();
        }
        Ok((
            DeviceLease {
                pool: self.clone(),
                charges: BTreeMap::from([(id, bytes)]),
            },
            start.map_or(Duration::ZERO, |t| t.elapsed()),
        ))
    }

    #[cfg(test)]
    pub(crate) fn issued(&self, id: usize) -> u64 {
        self.0.devices.lock().unwrap()[&id].next
    }

    /// Reserve (device ID, bytes) pairs together. Ranks on one device
    /// compete for the same limit. Positive requests fail while an earlier
    /// session is waiting on any requested device. Rejection leaves peaks unchanged.
    pub fn reserve(&self, requests: &[(usize, usize)]) -> Result<DeviceLease, TensorError> {
        let mut charges = BTreeMap::new();
        for &(id, bytes) in requests {
            let total = charges.entry(id).or_insert(0usize);
            *total = total.checked_add(bytes).ok_or_else(exhausted)?;
        }
        let mut devices = self.0.devices.lock().unwrap();
        for (id, &bytes) in &charges {
            let d = devices.get(id).ok_or_else(invalid)?;
            if bytes > 0 && (d.next != d.serving || bytes > d.usage.limit - d.usage.reserved) {
                return Err(exhausted());
            }
        }
        for (id, &bytes) in &charges {
            let d = &mut devices.get_mut(id).unwrap().usage;
            d.reserved += bytes;
            d.peak = d.peak.max(d.reserved);
        }
        Ok(DeviceLease {
            pool: self.clone(),
            charges,
        })
    }
}

impl DeviceLease {
    pub fn bytes(&self, device: usize) -> usize {
        self.charges.get(&device).copied().unwrap_or(0)
    }
}

impl Drop for DeviceLease {
    fn drop(&mut self) {
        let mut devices = self.pool.0.devices.lock().unwrap();
        for (id, &bytes) in &self.charges {
            devices.get_mut(id).unwrap().usage.reserved -= bytes;
        }
        self.pool.0.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_group_is_atomic_and_retry_preserves_other_owners() {
        assert!(DeviceBudgets::new(&[(0, 10), (0, 20)]).is_err());
        let budgets = DeviceBudgets::new(&[(0, 10), (1, 20)]).unwrap();
        let other = budgets.reserve(&[(1, 8)]).unwrap();
        for request in [
            &[(0, 10), (1, 13)][..],
            &[(0, 8), (0, 3)],
            &[(0, usize::MAX), (0, 1)],
            &[(0, 1), (2, 1)],
        ] {
            assert!(budgets.reserve(request).is_err());
            assert_eq!(budgets.usage(0).unwrap().peak, 0);
            assert_eq!(budgets.usage(1).unwrap().reserved, 8);
        }
        let request = [(0, 6), (1, 12), (0, 4)];
        let lease = budgets.clone().reserve(&request).unwrap();
        assert_eq!((lease.bytes(0), lease.bytes(1)), (10, 12));
        std::thread::spawn(move || drop(lease)).join().unwrap();
        assert_eq!(budgets.usage(0).unwrap().reserved, 0);
        assert_eq!(budgets.usage(1).unwrap().reserved, 8);
        drop(budgets.reserve(&request).unwrap());
        drop(other);
        assert_eq!(
            budgets.usage(1).unwrap(),
            DeviceUsage {
                limit: 20,
                reserved: 0,
                peak: 20
            }
        );
    }

    #[test]
    fn concurrent_sessions_cannot_overcommit() {
        let pool = DeviceBudgets::new(&[(0, 8), (1, 3)]).unwrap();
        let barrier = std::sync::Barrier::new(8);
        let count = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let held = pool.reserve(&[(0, 1), (1, 1)]);
                        barrier.wait();
                        held.is_ok()
                    })
                })
                .collect();
            jobs.into_iter()
                .filter_map(|j| j.join().unwrap().then_some(()))
                .count()
        });
        assert_eq!(count, 3);
        for id in [0, 1] {
            let d = pool.usage(id).unwrap();
            assert_eq!((d.peak, d.reserved), (3, 0));
        }
    }
}
