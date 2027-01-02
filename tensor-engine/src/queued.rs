//! Synchronous host graph calls lease independent CUDA streams.
pub(super) mod costs;
use crate::gpu::{Gpu, GraphBuffer};
use crate::lock_device;
use std::collections::{HashMap, HashSet};
use std::sync::{
    Arc, Mutex, OnceLock, RwLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tensor_engine_core::{TensorBatch, TensorBatchOutput, TensorDescriptor, TensorError};
use tensor_engine_ir::{Cardinality, ResolvedGraph};
use tensor_engine_runtime::{QueryQueue, RetainedReservation};

pub(super) const TOTAL_BYTES: usize = crate::accelerator::DEFAULT_CACHE_BYTES / 2;
const SHARED_BYTES: usize = TOTAL_BYTES / 4;
const WORKERS: usize = 2;
const WORKER_BYTES: usize = (TOTAL_BYTES - SHARED_BYTES) / WORKERS;

type Key = ([u8; 16], TensorDescriptor);
type Weight = Arc<GraphBuffer>;

struct Entry {
    buffer: OnceLock<Result<Weight, TensorError>>,
    // Keep the CUDA storage ahead of its reservation in drop order.
    _charge: RetainedReservation<Gpu>,
}

struct Cached {
    entry: Arc<Entry>,
    owners: HashSet<u64>,
    last_use: u64,
    bytes: usize,
}

#[derive(Default)]
struct Cache {
    weights: HashMap<Key, Cached>,
    bytes: usize,
    clock: u64,
}

pub(super) struct Scheduler {
    queue: Arc<QueryQueue<Gpu>>,
    cache: Mutex<Cache>,
    costs: Option<Arc<tensor_engine_runtime::CostModel>>,
    worker_bytes: usize,
    numerical: tensor_engine_runtime::NumericalPolicy,
}

static QUEUE: RwLock<Option<Scheduler>> = RwLock::new(None);
static CONSTANT_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn open(ordinal: usize) -> Result<Scheduler, TensorError> {
    let costs = costs::load()?;
    let numerical = match std::env::var("TE_C_ABI_NUMERICS") {
        Ok(value) => value.parse()?,
        Err(std::env::VarError::NotPresent) => tensor_engine_runtime::NumericalPolicy::Fast,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(TensorError::new(
                tensor_engine_core::ErrorCode::InvalidBuffer,
                "TE_C_ABI_NUMERICS is not UTF-8",
            ));
        }
    };
    let worker_bytes = match std::env::var_os("TE_C_ABI_WORK_BYTES") {
        Some(bytes) => bytes
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=WORKER_BYTES).contains(n))
            .ok_or_else(|| {
                TensorError::new(
                    tensor_engine_core::ErrorCode::InvalidBuffer,
                    "TE_C_ABI_WORK_BYTES exceeds the worker allowance or is invalid",
                )
            })?,
        None => WORKER_BYTES,
    };
    let workers = (0..WORKERS)
        .map(|_| Gpu::queue_worker(ordinal, worker_bytes))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Scheduler {
        queue: Arc::new(QueryQueue::with_workers(
            workers,
            TOTAL_BYTES,
            1024,
            Gpu::drain,
        )?),
        cache: Mutex::default(),
        costs,
        worker_bytes,
        numerical,
    })
}

impl Scheduler {
    fn resident_weight(&self, model: u64, key: &Key) -> Option<Arc<Entry>> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.clock += 1;
        let clock = cache.clock;
        let cached = cache.weights.get_mut(key)?;
        cached.entry.buffer.get()?.as_ref().ok()?;
        cached.last_use = clock;
        cached.owners.insert(model);
        Some(cached.entry.clone())
    }

    fn weight(&self, model: u64, key: Key, bytes: usize) -> Option<Arc<Entry>> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.clock += 1;
        let clock = cache.clock;
        if let Some(cached) = cache.weights.get_mut(&key) {
            cached.last_use = clock;
            cached.owners.insert(model);
            return Some(cached.entry.clone());
        }
        while bytes > SHARED_BYTES - cache.bytes {
            let victim = cache
                .weights
                .iter()
                .filter(|(_, cached)| Arc::strong_count(&cached.entry) == 1)
                .min_by_key(|(_, cached)| cached.last_use)
                .map(|(key, _)| key.clone())?;
            cache.remove(&victim);
        }
        let charge = self.queue.try_retain(bytes)?;
        let entry = Arc::new(Entry {
            buffer: OnceLock::new(),
            _charge: charge,
        });
        cache.weights.insert(
            key,
            Cached {
                entry: entry.clone(),
                owners: HashSet::from([model]),
                last_use: clock,
                bytes,
            },
        );
        cache.bytes += bytes;
        CONSTANT_BYTES.fetch_add(bytes, Ordering::Relaxed);
        Some(entry)
    }

    fn failed(&self, key: &Key, entry: &Arc<Entry>) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache
            .weights
            .get(key)
            .is_some_and(|old| Arc::ptr_eq(&old.entry, entry))
        {
            cache.remove(key);
        }
    }
}

impl Cache {
    fn remove(&mut self, key: &Key) {
        if let Some(weight) = self.weights.remove(key) {
            self.bytes -= weight.bytes;
            CONSTANT_BYTES.fetch_sub(weight.bytes, Ordering::Relaxed);
        }
    }
}

pub(super) fn replace(device: Option<Gpu>, queue: Option<Scheduler>) {
    let mut current = QUEUE.write().unwrap_or_else(|e| e.into_inner());
    *lock_device() = device;
    *current = queue;
    CONSTANT_BYTES.store(0, Ordering::Relaxed);
}

pub(super) fn release(model: u64) {
    if let Some(scheduler) = QUEUE.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let cache = scheduler.cache.get_mut().unwrap_or_else(|e| e.into_inner());
        cache.weights.retain(|_, weight| {
            weight.owners.remove(&model);
            if weight.owners.is_empty() {
                cache.bytes -= weight.bytes;
                false
            } else {
                true
            }
        });
        let mut remaining = cache.bytes;
        assert!(scheduler.queue.visit_idle_workers(|worker| {
            worker.release(model);
            remaining += worker.constant_bytes();
        }));
        CONSTANT_BYTES.store(remaining, Ordering::Relaxed);
    }
}

pub(super) fn constant_bytes() -> u64 {
    CONSTANT_BYTES.load(Ordering::Relaxed) as u64
}

pub(super) fn execute(
    model: u64,
    graph: &ResolvedGraph<'_>,
    inputs: &[TensorBatch<'_>],
    keys: &[Option<[u8; 16]>],
    outputs: &mut [TensorBatchOutput<'_>],
    cancellation: Option<Arc<AtomicBool>>,
) -> Option<Result<(), TensorError>> {
    let locked = QUEUE.read().unwrap_or_else(|e| e.into_inner());
    let scheduler = locked.as_ref()?;
    let query = scheduler.queue.query_with_cancellation(cancellation);
    // Keep entries alive until after with_worker returns or unwinds, including
    // its drain callback. Only idle entries can be evicted.
    let mut pins = Vec::new();
    Some(
        query.with_worker(scheduler.worker_bytes, |worker, context, _wait| {
            let before = worker.constant_bytes();
            let mut reserved = Vec::new();
            let mut candidates = Vec::new();
            for (slot, (&id, input)) in graph.graph().inputs().iter().zip(inputs).enumerate() {
                let Some(key) = keys.get(slot).copied().flatten() else {
                    continue;
                };
                let Ok(bytes) = input.descriptor.byte_size(1) else {
                    continue;
                };
                if graph.graph().cardinality(id) != Cardinality::Shared
                    || !graph.graph().is_required(id)
                    || !input.is_constant
                    || bytes == 0
                    || !bytes.is_multiple_of(4)
                    || bytes > SHARED_BYTES
                    || bytes != input.data.byte_len()
                {
                    continue;
                }
                let key = (key, input.descriptor.clone());
                if let Some(entry) = scheduler.resident_weight(model, &key) {
                    let weight = entry.buffer.get().unwrap().as_ref().unwrap();
                    reserved.resize_with(inputs.len(), || None);
                    reserved[slot] = worker.bind_weight(weight);
                    pins.push(entry);
                } else {
                    candidates.resize_with(inputs.len(), || None);
                    candidates[slot] = Some((key, bytes));
                }
            }
            let mut load = |device: &mut crate::accelerator::Device,
                            slot: usize,
                            data: tensor_engine_core::BufferView<'_>| {
                let Some((key, bytes)) = candidates.get(slot).and_then(Option::as_ref) else {
                    return Ok(None);
                };
                let Some(entry) = scheduler.weight(model, key.clone(), *bytes) else {
                    return Ok(None);
                };
                pins.push(entry.clone());
                let mut sent = 0;
                let weight = entry.buffer.get_or_init(|| {
                    device.upload_shared_weight(data).map(|buffer| {
                        sent = *bytes;
                        Arc::new(buffer)
                    })
                });
                match weight {
                    Ok(weight) => {
                        // SAFETY: publication follows upload completion. The query
                        // retains the entry across both execution and unwind drain.
                        Ok(unsafe { device.bind_shared_weight(weight) }
                            .map(|buffer| (buffer, sent)))
                    }
                    Err(error) => {
                        scheduler.failed(key, &entry);
                        Err(error.clone())
                    }
                }
            };
            let result = scheduler
                .numerical
                .execute(graph, inputs, outputs, |outputs| {
                    worker
                        .execute_queued(
                            model,
                            graph,
                            inputs,
                            keys,
                            outputs,
                            context,
                            reserved,
                            scheduler.costs.clone(),
                            &mut load,
                        )
                        .map(|_| ())
                });
            let after = worker.constant_bytes();
            if after >= before {
                CONSTANT_BYTES.fetch_add(after - before, Ordering::Relaxed);
            } else {
                CONSTANT_BYTES.fetch_sub(before - after, Ordering::Relaxed);
            }
            result.map(|_| ())
        }),
    )
}
