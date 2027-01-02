//! Shared retention for immutable storage reads. The cache accounts in bytes,
//! while the caller defines the namespace, range key and decoded representation.
use std::collections::HashMap;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use tensor_engine_core::{ErrorCode, TensorError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadOutcome {
    Hit,
    Coalesced,
    Loaded,
    Bypassed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadCacheUsage {
    /// Reserved storage includes loads awaiting publication.
    pub bytes: usize,
    pub peak_bytes: usize,
    pub evictions: u64,
}

struct Model {
    path: PathBuf,
    users: usize,
    bytes: usize,
}

struct Read<V> {
    value: OnceLock<Arc<V>>,
    abandoned: Mutex<bool>,
    changed: Condvar,
}

impl<V> Default for Read<V> {
    fn default() -> Self {
        Self {
            value: OnceLock::new(),
            abandoned: Mutex::new(false),
            changed: Condvar::new(),
        }
    }
}

impl<V> Read<V> {
    fn unused(entry: &Arc<Self>) -> bool {
        Arc::strong_count(entry) == 1
            && entry
                .value
                .get()
                .is_some_and(|value| Arc::strong_count(value) == 1)
    }

    fn wait<E>(&self, cancelled: &impl Fn() -> bool) -> Result<Option<(Arc<V>, ReadOutcome)>, E>
    where
        E: From<TensorError>,
    {
        let mut abandoned = lock(&self.abandoned);
        let mut waited = false;
        loop {
            check(cancelled)?;
            if let Some(value) = self.value.get() {
                let outcome = if waited {
                    ReadOutcome::Coalesced
                } else {
                    ReadOutcome::Hit
                };
                return Ok(Some((value.clone(), outcome)));
            }
            if *abandoned {
                return Ok(None);
            }
            waited = true;
            // The caller's cancellation signal is independent of publication.
            abandoned = self
                .changed
                .wait_timeout(abandoned, Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

struct Record<V> {
    read: Arc<Read<V>>,
    bytes: usize,
    last: AtomicU64,
}

impl<V> Record<V> {
    fn acquire<'a, K: Clone + Eq + Hash>(&self, bytes: usize, last: u64) -> Acquisition<'a, K, V> {
        if self.bytes != bytes {
            return Acquisition::Bypass;
        }
        self.last.fetch_max(last, Ordering::Relaxed);
        if let Some(value) = self.read.value.get() {
            Acquisition::Hit(value.clone())
        } else {
            Acquisition::Wait(self.read.clone())
        }
    }
}

struct State<K, V> {
    paths: HashMap<PathBuf, u64>,
    models: HashMap<u64, Model>,
    entries: HashMap<(u64, K), Record<V>>,
    next_model: u64,
    usage: ReadCacheUsage,
}

/// A host cache shared across independent queries. Open namespaces share
/// equal byte entitlements, independent of the number of queries per model.
/// Idle capacity can be borrowed. An entitled miss reclaims idle borrowed
/// entries before replacing its own oldest entry.
pub struct SharedReadCache<K: Clone + Eq + Hash, V> {
    bytes: usize,
    born: Instant,
    state: RwLock<State<K, V>>,
}

/// A claim to one immutable backing source. Last release drops idle entries.
/// Values retained by callers stay charged until their last external pin drops.
pub struct ReadCacheLease<K: Clone + Eq + Hash, V> {
    pool: Arc<SharedReadCache<K, V>>,
    model: u64,
}

impl<K: Clone + Eq + Hash, V> SharedReadCache<K, V> {
    pub fn new(bytes: usize) -> Self {
        Self {
            bytes,
            born: Instant::now(),
            state: RwLock::new(State {
                paths: HashMap::new(),
                models: HashMap::new(),
                entries: HashMap::new(),
                next_model: 0,
                usage: ReadCacheUsage::default(),
            }),
        }
    }

    /// Register an immutable source. Callers sharing a namespace must use
    /// the same bytes for each key and keep the source immutable until
    /// the namespace's last lease is released.
    pub fn register(self: &Arc<Self>, path: PathBuf) -> ReadCacheLease<K, V> {
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        let model = if let Some(&model) = s.paths.get(&path) {
            model
        } else {
            let model = s.next_model;
            s.next_model += 1;
            s.paths.insert(path.clone(), model);
            s.models.insert(
                model,
                Model {
                    path,
                    users: 0,
                    bytes: 0,
                },
            );
            model
        };
        s.models.get_mut(&model).unwrap().users += 1;
        ReadCacheLease {
            pool: self.clone(),
            model,
        }
    }

    pub fn usage(&self) -> ReadCacheUsage {
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        s.prune_inactive();
        s.usage
    }
}

impl<K: Clone + Eq + Hash, V> ReadCacheLease<K, V> {
    pub fn usage(&self) -> ReadCacheUsage {
        self.pool.usage()
    }

    pub fn share(&self) -> usize {
        self.pool.bytes
            / self
                .pool
                .state
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .paths
                .len()
    }

    /// Insert or obtain an immutable value sized at `bytes`. Concurrent
    /// misses for the same key share one loader. If pinned allocations
    /// prevent retention, run the caller's loader without caching its result.
    /// Loaders must not recursively request their own key.
    pub fn get_or_load<E: From<TensorError>>(
        &self,
        key: &K,
        bytes: usize,
        cancelled: impl Fn() -> bool,
        load: impl FnOnce() -> Result<V, E>,
    ) -> Result<(Arc<V>, ReadOutcome), E> {
        let key = (self.model, key.clone());
        loop {
            check(&cancelled)?;
            match self.acquire(&key, bytes) {
                Acquisition::Hit(value) => return Ok((value, ReadOutcome::Hit)),
                Acquisition::Wait(read) => {
                    if let Some(value) = read.wait(&cancelled)? {
                        return Ok(value);
                    }
                }
                Acquisition::Load(flight) => {
                    let value = Arc::new(load()?);
                    check(&cancelled)?;
                    flight.publish(value.clone());
                    return Ok((value, ReadOutcome::Loaded));
                }
                Acquisition::Bypass => {
                    let value = Arc::new(load()?);
                    check(&cancelled)?;
                    return Ok((value, ReadOutcome::Bypassed));
                }
            }
        }
    }

    /// Inspect a retained value without starting a load or waiting for it.
    pub fn ready(&self, key: &K) -> Option<Arc<V>> {
        let s = self.pool.state.read().unwrap_or_else(|e| e.into_inner());
        s.entries
            .get(&(self.model, key.clone()))?
            .read
            .value
            .get()
            .cloned()
    }

    fn acquire(&self, key: &(u64, K), bytes: usize) -> Acquisition<'_, K, V> {
        let last = self
            .pool
            .born
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        {
            let s = self.pool.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(record) = s.entries.get(key) {
                return record.acquire(bytes, last);
            }
        }
        let mut s = self.pool.state.write().unwrap_or_else(|e| e.into_inner());
        s.prune_inactive();
        if let Some(record) = s.entries.get(key) {
            return record.acquire(bytes, last);
        }
        if bytes == 0 || bytes > self.pool.bytes || !s.make_room(self.model, bytes, self.pool.bytes)
        {
            return Acquisition::Bypass;
        }
        let read = Arc::new(Read::default());
        s.usage.bytes += bytes;
        s.usage.peak_bytes = s.usage.peak_bytes.max(s.usage.bytes);
        s.models.get_mut(&self.model).unwrap().bytes += bytes;
        s.entries.insert(
            key.clone(),
            Record {
                read: read.clone(),
                bytes,
                last: AtomicU64::new(last),
            },
        );
        Acquisition::Load(Flight {
            pool: &self.pool,
            key: key.clone(),
            read,
            published: false,
        })
    }
}

impl<K: Clone + Eq + Hash, V> Drop for ReadCacheLease<K, V> {
    fn drop(&mut self) {
        let mut s = self.pool.state.write().unwrap_or_else(|e| e.into_inner());
        let model = s.models.get_mut(&self.model).unwrap();
        model.users -= 1;
        if model.users == 0 {
            let path = model.path.clone();
            s.paths.remove(&path);
            s.prune_inactive();
        }
    }
}

impl<K: Clone + Eq + Hash, V> State<K, V> {
    fn remove(&mut self, key: &(u64, K)) {
        if let Some(record) = self.entries.remove(key) {
            self.usage.bytes -= record.bytes;
            self.models.get_mut(&key.0).unwrap().bytes -= record.bytes;
        }
    }

    fn prune_inactive(&mut self) {
        if self.models.len() == self.paths.len() {
            return;
        }
        self.entries.retain(|key, record| {
            let owner = self.models.get_mut(&key.0).unwrap();
            if owner.users > 0 || !Read::unused(&record.read) {
                return true;
            }
            owner.bytes -= record.bytes;
            self.usage.bytes -= record.bytes;
            false
        });
        self.models
            .retain(|_, model| model.users > 0 || model.bytes > 0);
    }

    fn make_room(&mut self, model: u64, bytes: usize, budget: usize) -> bool {
        let short = bytes.saturating_sub(budget - self.usage.bytes);
        if short == 0 {
            return true;
        }
        let share = budget / self.paths.len();
        let entitled = bytes <= share.saturating_sub(self.models[&model].bytes);
        let candidates = self.entries.iter().filter(|(key, record)| {
            (key.0 == model || entitled && self.models[&key.0].bytes > share)
                && Read::unused(&record.read)
        });
        let priority = |(key, record): &(&(u64, K), &Record<V>)| {
            (key.0 == model, record.last.load(Ordering::Relaxed))
        };
        // Equal-sized storage blocks commonly need just one eviction.
        if let Some((key, record)) = candidates.clone().min_by_key(priority)
            && record.bytes >= short
        {
            let key = key.clone();
            self.remove(&key);
            self.usage.evictions += 1;
            return true;
        }
        let mut candidates: Vec<_> = candidates.collect();
        candidates.sort_unstable_by_key(priority);

        let mut recovered = 0;
        let mut reclaimed: HashMap<u64, usize> = HashMap::new();
        let mut victims = Vec::new();
        for (key, record) in candidates {
            let owner = key.0;
            let taken = reclaimed.entry(owner).or_default();
            if owner != model && self.models[&owner].bytes - *taken <= share {
                continue;
            }
            *taken += record.bytes;
            recovered += record.bytes;
            victims.push(key.clone());
            if recovered >= short {
                for key in victims {
                    self.remove(&key);
                    self.usage.evictions += 1;
                }
                return true;
            }
        }
        // Do not evict a partial set when the candidate cannot fit.
        false
    }
}

enum Acquisition<'a, K: Clone + Eq + Hash, V> {
    Hit(Arc<V>),
    Wait(Arc<Read<V>>),
    Load(Flight<'a, K, V>),
    Bypass,
}

struct Flight<'a, K: Clone + Eq + Hash, V> {
    pool: &'a SharedReadCache<K, V>,
    key: (u64, K),
    read: Arc<Read<V>>,
    published: bool,
}

impl<K: Clone + Eq + Hash, V> Flight<'_, K, V> {
    fn publish(mut self, value: Arc<V>) {
        let _guard = lock(&self.read.abandoned);
        assert!(self.read.value.set(value).is_ok());
        self.published = true;
        self.read.changed.notify_all();
    }
}

impl<K: Clone + Eq + Hash, V> Drop for Flight<'_, K, V> {
    fn drop(&mut self) {
        if !self.published {
            self.pool
                .state
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.key);
            *lock(&self.read.abandoned) = true;
            self.read.changed.notify_all();
        }
    }
}

fn check<E: From<TensorError>>(cancelled: &impl Fn() -> bool) -> Result<(), E> {
    if cancelled() {
        Err(TensorError::new(ErrorCode::Cancelled, "storage read cancelled").into())
    } else {
        Ok(())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    type Pool = SharedReadCache<u32, Vec<u8>>;
    type Lease = ReadCacheLease<u32, Vec<u8>>;

    fn get(cache: &Lease, key: u32, size: usize) -> (Arc<Vec<u8>>, ReadOutcome) {
        cache
            .get_or_load(
                &key,
                size,
                || false,
                || Ok::<_, TensorError>(vec![key as u8; size]),
            )
            .unwrap()
    }

    #[test]
    fn loan_is_reclaimed_without_evicting_protected_model() {
        let pool = Arc::new(Pool::new(12));
        let a = pool.register("a".into());
        assert_eq!(get(&a, 1, 4).1, ReadOutcome::Loaded);
        assert_eq!(get(&a, 2, 4).1, ReadOutcome::Loaded);
        assert_eq!(get(&a, 3, 4).1, ReadOutcome::Loaded);
        let b = pool.register("b".into());
        assert_eq!(a.share(), 6);
        assert_eq!(get(&b, 1, 4).1, ReadOutcome::Loaded);
        assert!(a.ready(&1).is_none());
        assert!(a.ready(&2).is_some());
        assert!(a.ready(&3).is_some());
        assert_eq!(get(&a, 4, 4).1, ReadOutcome::Loaded);
        assert!(b.ready(&1).is_some());
        assert_eq!(pool.usage().peak_bytes, 12);
        assert_eq!(pool.usage().evictions, 2);
    }

    #[test]
    fn aliases_keep_pins_charged_across_last_release_and_reopen() {
        let pool = Arc::new(Pool::new(8));
        let a = pool.register("source".into());
        let b = pool.register("source".into());
        assert_eq!(a.share(), 8);
        let pin = get(&a, 1, 8).0;
        let alias = get(&b, 1, 8);
        assert!(Arc::ptr_eq(&pin, &alias.0));
        assert_eq!(alias.1, ReadOutcome::Hit);
        assert_eq!(get(&b, 2, 4).1, ReadOutcome::Bypassed);
        drop(alias);
        drop(a);
        drop(b);
        assert_eq!(pool.usage().bytes, 8);
        let reopened = pool.register("source".into());
        assert!(reopened.ready(&1).is_none());
        assert_eq!(get(&reopened, 1, 8).1, ReadOutcome::Bypassed);
        drop(pin);
        assert_eq!(pool.usage().bytes, 0);
        assert_eq!(get(&reopened, 1, 8).1, ReadOutcome::Loaded);
    }

    #[test]
    fn a_failed_load_does_not_publish_or_keep_its_reservation() {
        let pool = Arc::new(Pool::new(8));
        let lease = pool.register("a".into());
        let error = lease
            .get_or_load(
                &1,
                8,
                || false,
                || {
                    Err(TensorError::new(
                        ErrorCode::InvalidBuffer,
                        "test read failure",
                    ))
                },
            )
            .unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidBuffer);
        assert!(lease.ready(&1).is_none());
        assert_eq!(pool.usage().bytes, 0);
        assert_eq!(get(&lease, 1, 8).1, ReadOutcome::Loaded);
    }

    #[test]
    fn waiters_share_publication_and_can_cancel_independently() {
        let pool = Arc::new(Pool::new(8));
        let owner = pool.register("a".into());
        let waiter = pool.register("a".into());
        let cancelled = pool.register("a".into());
        let stop = AtomicBool::new(false);
        let (started, pending) = mpsc::channel();
        let (complete, release) = mpsc::channel();
        std::thread::scope(|scope| {
            let loading = scope.spawn(move || {
                owner
                    .get_or_load(
                        &1,
                        8,
                        || false,
                        || {
                            started.send(()).unwrap();
                            release.recv().unwrap();
                            Ok::<_, TensorError>(vec![7; 8])
                        },
                    )
                    .unwrap()
            });
            pending.recv().unwrap();
            let (notified, waiting) = mpsc::channel();
            let signal = &stop;
            let stopped = scope.spawn(move || {
                let checks = std::cell::Cell::new(0);
                let result = cancelled.get_or_load(
                    &1,
                    8,
                    || {
                        let i = checks.get();
                        checks.set(i + 1);
                        if i == 1 {
                            notified.send(()).unwrap();
                        }
                        signal.load(Ordering::Acquire)
                    },
                    || -> Result<_, TensorError> { panic!("second loader") },
                );
                assert_eq!(result.unwrap_err().code(), ErrorCode::Cancelled);
            });
            waiting.recv().unwrap();
            stop.store(true, Ordering::Release);
            stopped.join().unwrap();

            let (notified, waiting) = mpsc::channel();
            let received = scope.spawn(move || {
                let checks = std::cell::Cell::new(0);
                waiter
                    .get_or_load(
                        &1,
                        8,
                        || {
                            let i = checks.get();
                            checks.set(i + 1);
                            if i == 1 {
                                notified.send(()).unwrap();
                            }
                            false
                        },
                        || -> Result<_, TensorError> { panic!("second loader") },
                    )
                    .unwrap()
            });
            waiting.recv().unwrap();
            complete.send(()).unwrap();
            let owner = loading.join().unwrap();
            let other = received.join().unwrap();
            assert_eq!(other.1, ReadOutcome::Coalesced);
            assert!(Arc::ptr_eq(&owner.0, &other.0));
        });
        assert_eq!(pool.usage().peak_bytes, 8);
    }
}
