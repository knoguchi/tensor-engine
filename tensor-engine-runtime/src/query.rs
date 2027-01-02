//! Bounded FIFO execution of independent host-output graphs.
//! Callers keep their borrowed batches on their own threads while waiting.
use crate::{Device, DeviceResources, DeviceSession};
use std::collections::VecDeque;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};
use tensor_engine_core::{ErrorCode, TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_ir::ResolvedGraph;

const NEW: u8 = 0;
const WAITING: u8 = 1;
const RUNNING: u8 = 2;
const CANCEL: u8 = 3;
const DONE: u8 = 4;

#[derive(Default)]
struct Memory {
    live: AtomicUsize,
    peak: AtomicUsize,
}

#[derive(Default)]
pub(crate) struct Signal {
    // Transitions are serialized by the queue lock. Workers check without it.
    phase: AtomicU8,
    submitted: AtomicUsize,
    memory: Arc<Memory>,
    bytes: AtomicUsize,
    cancellation: Option<Arc<AtomicBool>>,
}

impl Signal {
    fn phase(&self) -> u8 {
        self.phase.load(Ordering::Acquire)
    }
    fn set(&self, phase: u8) {
        self.phase.store(phase, Ordering::Release);
    }
    pub(crate) fn check(&self) -> Result<(), TensorError> {
        if self.phase() == CANCEL
            || self
                .cancellation
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            Err(cancelled())
        } else {
            Ok(())
        }
    }
    pub(crate) fn submitted(&self) {
        self.submitted.fetch_add(1, Ordering::Release);
    }
    // A single executing thread reports live placement bytes per request.
    pub(crate) fn resize(&self, bytes: usize) {
        let old = self.bytes.swap(bytes, Ordering::Relaxed);
        if bytes > old {
            let add = bytes - old;
            let now = self.memory.live.fetch_add(add, Ordering::Relaxed) + add;
            self.memory.peak.fetch_max(now, Ordering::Relaxed);
        } else if bytes < old {
            self.memory.live.fetch_sub(old - bytes, Ordering::Relaxed);
        }
    }
}

fn cancelled() -> TensorError {
    TensorError::new(ErrorCode::Cancelled, "query cancelled")
}
fn exhausted(message: &str) -> TensorError {
    TensorError::new(ErrorCode::ResourceExhausted, message)
}

/// Counters for the lifetime of a queue. Device bytes are logical placement
/// bytes and exclude allocator pools, staging and the device context.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueStats {
    pub running: usize,
    pub waiting: usize,
    pub reserved_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub retained_bytes: usize,
    pub peak_committed_bytes: usize,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub peak_running: usize,
    pub peak_waiting: usize,
    pub rejected: usize,
    pub cancelled: usize,
}

struct Pool<D> {
    idle: Vec<D>,
    pending: VecDeque<Arc<Signal>>,
    stats: QueueStats,
}

/// One pool per GPU. Each device (typically an independent stream) is
/// exclusively leased from dispatch through completion of deferred work.
pub struct QueryQueue<D> {
    pool: Mutex<Pool<D>>,
    wake: Condvar,
    budget: usize,
    max_waiting: usize,
    memory: Arc<Memory>,
    drain: fn(&mut D) -> Result<(), TensorError>,
}

/// Single-use query. Share a reference with another thread to cancel it.
pub struct Query<'a, D> {
    queue: &'a QueryQueue<D>,
    signal: Arc<Signal>,
}

/// Successful completion, including queue time and device resource use.
#[derive(Clone, Copy, Debug)]
pub struct QueryReport {
    pub wait: Duration,
    pub resources: DeviceResources,
}

impl<D: Device> QueryQueue<D> {
    /// Admission reserves the requested device budget, never exceeding
    /// total_bytes. Zero waiting slots gives immediate backpressure.
    pub fn new(
        devices: Vec<D>,
        total_bytes: usize,
        max_waiting: usize,
    ) -> Result<Self, TensorError> {
        Self::with_workers(devices, total_bytes, max_waiting, D::finish)
    }
}

impl<D> QueryQueue<D> {
    /// Construct a queue of workers that own their device and caches.
    pub fn with_workers(
        devices: Vec<D>,
        total_bytes: usize,
        max_waiting: usize,
        drain: fn(&mut D) -> Result<(), TensorError>,
    ) -> Result<Self, TensorError> {
        if devices.is_empty() || total_bytes == 0 {
            return Err(exhausted("query queue needs devices and a nonzero budget"));
        }
        Ok(Self {
            pool: Mutex::new(Pool {
                idle: devices,
                pending: VecDeque::new(),
                stats: QueueStats::default(),
            }),
            wake: Condvar::new(),
            budget: total_bytes,
            max_waiting,
            memory: Arc::default(),
            drain,
        })
    }
    /// Creating a handle consumes no admission slot. FIFO order starts at execute.
    pub fn query(&self) -> Query<'_, D> {
        self.query_with_cancellation(None)
    }

    pub fn query_with_cancellation(&self, cancellation: Option<Arc<AtomicBool>>) -> Query<'_, D> {
        Query {
            queue: self,
            signal: Arc::new(Signal {
                phase: AtomicU8::new(NEW),
                submitted: AtomicUsize::new(0),
                memory: self.memory.clone(),
                bytes: AtomicUsize::new(0),
                cancellation,
            }),
        }
    }
    /// Visit every worker when the caller has exclusive access to the queue.
    pub fn workers_mut(&mut self) -> &mut [D] {
        self.pool.get_mut().unwrap().idle.as_mut_slice()
    }

    /// Mutate idle workers while admission is excluded. Returns false if
    /// any calls are running or waiting.
    pub fn visit_idle_workers(&self, mut visit: impl FnMut(&mut D)) -> bool {
        let mut pool = self.pool.lock().unwrap();
        if pool.stats.running != 0 || !pool.pending.is_empty() {
            return false;
        }
        // Drop the queue guard only once the visitor finishes.
        for worker in &mut pool.idle {
            visit(worker);
        }
        true
    }

    /// Reserve bytes for an allocation retained across worker leases.
    pub fn try_retain(self: &Arc<Self>, bytes: usize) -> Option<RetainedReservation<D>> {
        let mut pool = self.pool.lock().unwrap();
        if bytes > self.budget - pool.stats.reserved_bytes - pool.stats.retained_bytes {
            return None;
        }
        pool.stats.retained_bytes += bytes;
        pool.stats.peak_committed_bytes = pool
            .stats
            .peak_committed_bytes
            .max(pool.stats.retained_bytes + pool.stats.reserved_bytes);
        Some(RetainedReservation {
            queue: self.clone(),
            bytes,
        })
    }

    pub fn stats(&self) -> QueueStats {
        let pool = self.pool.lock().unwrap();
        QueueStats {
            waiting: pool.pending.len(),
            live_bytes: self.memory.live.load(Ordering::Relaxed),
            peak_bytes: self.memory.peak.load(Ordering::Relaxed),
            ..pool.stats
        }
    }
}

/// Persistent allocation charge. Drop after releasing the device allocation.
pub struct RetainedReservation<D> {
    queue: Arc<QueryQueue<D>>,
    bytes: usize,
}

impl<D> Drop for RetainedReservation<D> {
    fn drop(&mut self) {
        let mut pool = self.queue.pool.lock().unwrap();
        pool.stats.retained_bytes -= self.bytes;
        self.queue.wake.notify_all();
    }
}

struct Lease<'a, D> {
    query: &'a Query<'a, D>,
    device: Option<D>,
    budget: usize,
}

impl<D> Lease<'_, D> {
    // Linearize completion against cancellation after DeviceSession drains.
    fn release(&mut self) -> bool {
        let Some(device) = self.device.take() else {
            return false;
        };
        let q = self.query.queue;
        let signal = &self.query.signal;
        let mut p = q.pool.lock().unwrap();
        let cancelled = signal.check().is_err();
        signal.set(DONE);
        signal.resize(0);
        p.stats.running -= 1;
        p.stats.reserved_bytes -= self.budget;
        p.idle.push(device);
        q.wake.notify_all();
        cancelled
    }
}

impl<D> Drop for Lease<'_, D> {
    fn drop(&mut self) {
        if let Some(d) = &mut self.device {
            let _ = (self.query.queue.drain)(d);
            self.release();
        }
    }
}

impl<D> Query<'_, D> {
    /// Request cooperative cancellation. Waiting queries leave the FIFO
    /// immediately. A running query keeps its reservation until it drains.
    /// Returns false if already cancelled, rejected or finished.
    pub fn cancel(&self) -> bool {
        let q = self.queue;
        let mut p = q.pool.lock().unwrap();
        match self.signal.phase() {
            WAITING => p.pending.retain(|v| !Arc::ptr_eq(v, &self.signal)),
            RUNNING | NEW => {}
            _ => return false,
        }
        self.signal.set(CANCEL);
        p.stats.cancelled += 1;
        q.wake.notify_all();
        true
    }
    /// Number of dispatched graph operations, including host fallbacks.
    pub fn submitted_ops(&self) -> usize {
        self.signal.submitted.load(Ordering::Acquire)
    }

    fn acquire(&self, budget: usize) -> Result<Lease<'_, D>, TensorError> {
        let q = self.queue;
        let mut p = q.pool.lock().unwrap();
        self.signal.check()?;
        if self.signal.phase() != NEW {
            return Err(TensorError::new(
                ErrorCode::InvalidBuffer,
                "query already submitted",
            ));
        }
        let fits = |p: &Pool<D>| {
            !p.idle.is_empty()
                && budget <= q.budget - p.stats.reserved_bytes - p.stats.retained_bytes
        };
        let immediate = p.pending.is_empty() && fits(&p);
        if budget == 0 || budget > q.budget || (!immediate && p.pending.len() >= q.max_waiting) {
            p.stats.rejected += 1;
            self.signal.set(DONE);
            return Err(exhausted(if budget == 0 || budget > q.budget {
                "query reservation outside queue budget"
            } else {
                "query queue full"
            }));
        }
        if !immediate {
            self.signal.set(WAITING);
            p.pending.push_back(self.signal.clone());
            p.stats.peak_waiting = p.stats.peak_waiting.max(p.pending.len());
            loop {
                p = if self.signal.cancellation.is_some() {
                    q.wake.wait_timeout(p, Duration::from_millis(5)).unwrap().0
                } else {
                    q.wake.wait(p).unwrap()
                };
                if let Err(error) = self.signal.check() {
                    p.pending.retain(|v| !Arc::ptr_eq(v, &self.signal));
                    if self.signal.phase() != CANCEL {
                        p.stats.cancelled += 1;
                        self.signal.set(CANCEL);
                    }
                    q.wake.notify_all();
                    return Err(error);
                }
                if p.pending
                    .front()
                    .is_some_and(|v| Arc::ptr_eq(v, &self.signal))
                    && fits(&p)
                {
                    p.pending.pop_front();
                    break;
                }
            }
        }
        self.signal.set(RUNNING);
        p.stats.running += 1;
        p.stats.reserved_bytes += budget;
        p.stats.peak_reserved_bytes = p.stats.peak_reserved_bytes.max(p.stats.reserved_bytes);
        p.stats.peak_committed_bytes = p
            .stats
            .peak_committed_bytes
            .max(p.stats.retained_bytes + p.stats.reserved_bytes);
        p.stats.peak_running = p.stats.peak_running.max(p.stats.running);
        let device = p.idle.pop().unwrap();
        // More than one waiter may now fit.
        if !p.pending.is_empty() {
            q.wake.notify_all();
        }
        Ok(Lease {
            query: self,
            device: Some(device),
            budget,
        })
    }

    /// Run on an exclusively leased worker. Complete or drain submitted work
    /// before returning. On unwinding the queue invokes its drain callback.
    pub fn with_worker<T>(
        &self,
        budget: usize,
        run: impl FnOnce(&mut D, QueryContext, Duration) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        let start = Instant::now();
        let mut lease = self.acquire(budget)?;
        let result = run(
            lease.device.as_mut().unwrap(),
            QueryContext(self.signal.clone()),
            start.elapsed(),
        );
        if lease.release() && result.is_ok() {
            Err(cancelled())
        } else {
            result
        }
    }
}

/// Cancellation and resource accounting for a leased worker.
pub struct QueryContext(Arc<Signal>);

impl QueryContext {
    pub fn attach<D: Device>(self, session: &mut DeviceSession<'_, D>) {
        session.query = Some(self.0);
    }
}

impl<D: Device> Query<'_, D> {
    /// Execute one host-backed graph. Discard outputs on any error.
    pub fn execute(
        &self,
        graph: &ResolvedGraph<'_>,
        inputs: &[TensorBatch<'_>],
        outputs: &mut [TensorBatchOutput<'_>],
        budget: usize,
    ) -> Result<QueryReport, TensorError> {
        self.with_worker(budget, |device, context, wait| {
            let mut session = DeviceSession::new(device);
            context.attach(&mut session);
            session.execute(graph, inputs, &[], outputs, budget)?;
            Ok(QueryReport {
                wait,
                resources: session.resources(),
            })
        })
    }
}

/// One-shot cancellation handle for a shared model execution. May be
/// cancelled from a different thread without locking the cache.
#[derive(Default)]
pub struct ModelRequest {
    signal: Arc<Signal>,
}

impl ModelRequest {
    /// True if cancellation won the race with completion.
    pub fn cancel(&self) -> bool {
        [NEW, RUNNING].into_iter().any(|phase| {
            self.signal
                .phase
                .compare_exchange(phase, CANCEL, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        })
    }

    pub(crate) fn run<T>(
        &self,
        f: impl FnOnce(Arc<Signal>) -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        self.signal
            .phase
            .compare_exchange(NEW, RUNNING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|p| {
                if p == CANCEL {
                    cancelled()
                } else {
                    TensorError::new(ErrorCode::InvalidBuffer, "model request already used")
                }
            })?;
        let result = f(self.signal.clone());
        self.signal.resize(0);
        if self.signal.phase.swap(DONE, Ordering::AcqRel) == CANCEL && result.is_ok() {
            return Err(cancelled());
        }
        result
    }
}
