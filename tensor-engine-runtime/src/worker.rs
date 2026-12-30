//! Session-local CPU side of shared tiled products.
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use tensor_engine_core::{ErrorCode, TensorBatch, TensorBatchOutput, TensorError};
use tensor_engine_cpu::{PackedMatrix, matmul, matmul_packed};

/// Cumulative worker counters since session creation or clear().
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerStats {
    pub starts: usize,
    pub calls: usize,
    pub packs: usize,
    pub hits: usize,
    /// Live panel capacity, excluding the thread stack.
    pub packed_bytes: usize,
    pub peak_packed_bytes: usize,
}

pub(crate) type WeightId = (usize, [u8; 16]);

struct Cached {
    id: WeightId,
    shape: Vec<usize>,
    matrix: PackedMatrix,
}

#[derive(Default)]
pub(crate) struct Worker {
    pool: Option<ThreadPool>,
    cache: Option<Cached>,
    pub stats: WorkerStats,
    pub timing: Option<crate::MatmulTiming>,
}

#[derive(Clone, Copy)]
pub(crate) struct Readiness {
    pub started: bool,
    pub packed: bool,
}

impl Worker {
    pub fn readiness(&self, id: Option<WeightId>, shape: &[usize]) -> Readiness {
        Readiness {
            started: self.pool.is_some(),
            packed: self
                .cache
                .as_ref()
                .is_some_and(|c| Some(c.id) == id && c.shape == shape),
        }
    }

    pub fn run<T>(
        &mut self,
        id: Option<WeightId>,
        x: TensorBatch<'_>,
        w: TensorBatch<'_>,
        mut out: TensorBatchOutput<'_>,
        gpu: impl FnOnce() -> Result<T, TensorError>,
    ) -> Result<T, TensorError> {
        if self.pool.is_none() {
            self.pool = Some(
                ThreadPoolBuilder::new()
                    .num_threads(1)
                    .thread_name(|_| "tensor-matmul".into())
                    .build()
                    .map_err(|e| {
                        TensorError::new(
                            ErrorCode::ResourceExhausted,
                            format!("MatMul worker: {e}"),
                        )
                    })?,
            );
            self.stats.starts += 1;
        }
        let cache = &mut self.cache;
        let stats = &mut self.stats;
        let mut host = Ok(());
        let start = self.timing.as_ref().map(|_| std::time::Instant::now());
        let mut cpu = None;
        let mut device_done = None;
        // The private scope joins even if the device fails. Neither input
        // nor output borrows can escape, and CUDA stays on the caller.
        let device = self.pool.as_ref().unwrap().in_place_scope(|scope| {
            let result = &mut host;
            let completion = &mut cpu;
            scope.spawn(move |_| {
                let dispatch = start.map(|s| s.elapsed());
                *result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stats.calls += 1;
                    if cache
                        .as_ref()
                        .is_some_and(|c| Some(c.id) != id || c.shape != w.descriptor.shape)
                    {
                        *cache = None;
                        stats.packed_bytes = 0;
                    }
                    if let Some(id) = id
                        && x.rows >= PackedMatrix::MIN_ROWS
                    {
                        if cache.is_some() {
                            stats.hits += 1;
                        } else if let Some(matrix) = PackedMatrix::new(&w) {
                            stats.packs += 1;
                            stats.packed_bytes = matrix.bytes();
                            stats.peak_packed_bytes =
                                stats.peak_packed_bytes.max(stats.packed_bytes);
                            *cache = Some(Cached {
                                id,
                                shape: w.descriptor.shape.clone(),
                                matrix,
                            });
                        }
                        if let Some(c) = cache {
                            return matmul_packed(&x, &w, &c.matrix, &mut out);
                        }
                    }
                    matmul(&x, &w, &mut out)
                }))
                .unwrap_or_else(|_| {
                    Err(TensorError::new(
                        ErrorCode::Internal,
                        "MatMul worker panicked",
                    ))
                });
                *completion = dispatch.zip(start.map(|s| s.elapsed()));
            });
            let value = gpu();
            device_done = start.map(|s| s.elapsed());
            value
        })?;
        host?;
        if let (Some(t), Some((dispatch, done)), Some(end)) = (&mut self.timing, cpu, device_done) {
            t.dispatch = dispatch;
            t.cpu_done = done;
            t.device_done = end;
        }
        Ok(device)
    }
}
