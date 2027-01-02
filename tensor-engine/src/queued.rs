//! Synchronous host graph calls lease independent CUDA streams.
use crate::gpu::Gpu;
use crate::lock_device;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tensor_engine_core::{TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_ir::ResolvedGraph;
use tensor_engine_runtime::QueryQueue;

pub(super) const WORKER_BYTES: usize = crate::accelerator::DEFAULT_CACHE_BYTES / 4;
const WORKERS: usize = 2;

static QUEUE: RwLock<Option<QueryQueue<Gpu>>> = RwLock::new(None);
static CONSTANT_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn open(ordinal: usize) -> Result<QueryQueue<Gpu>, TensorError> {
    let workers = (0..WORKERS)
        .map(|_| Gpu::queue_worker(ordinal, WORKER_BYTES))
        .collect::<Result<Vec<_>, _>>()?;
    QueryQueue::with_workers(workers, WORKERS * WORKER_BYTES, 1024, Gpu::drain)
}

pub(super) fn replace(device: Option<Gpu>, queue: Option<QueryQueue<Gpu>>) {
    // Wait for all host calls before replacing the selected device.
    let mut current = QUEUE.write().unwrap_or_else(|e| e.into_inner());
    *lock_device() = device;
    *current = queue;
    CONSTANT_BYTES.store(0, Ordering::Relaxed);
}

pub(super) fn release(model: u64) {
    if let Some(queue) = QUEUE.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let mut remaining = 0;
        for worker in queue.workers_mut() {
            worker.release(model);
            remaining += worker.constant_bytes();
        }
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
    let queue = QUEUE.read().unwrap_or_else(|e| e.into_inner());
    let query = queue.as_ref()?.query_with_cancellation(cancellation);
    Some(query.with_worker(WORKER_BYTES, |worker, context, _wait| {
        let before = worker.constant_bytes();
        let result = worker.execute_queued(model, graph, inputs, keys, outputs, context);
        let after = worker.constant_bytes();
        if after >= before {
            CONSTANT_BYTES.fetch_add(after - before, Ordering::Relaxed);
        } else {
            CONSTANT_BYTES.fetch_sub(before - after, Ordering::Relaxed);
        }
        result
    }))
}
