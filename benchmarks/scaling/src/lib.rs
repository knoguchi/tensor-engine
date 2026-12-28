//! Shared parts of the scaling benchmarks.
//!
//! Run a program from `benchmarks/scaling` on Linux with
//! `cargo run --release --bin c_api`. `gpu_export` also needs `--features cuda`
//! and nvcc. The threads are pinned to the CPUs of an i7-14700KF. List those of
//! another machine in `CPUS`, for example `CPUS=0,1,2,3`.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use tensor_engine_core::*;
use tensor_engine_ir::*;

/// Width of every layer.
pub const N: usize = 1024;

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
}

/// Keeps the calling thread on one CPU.
pub fn pin(cpu: usize) {
    let mut mask = [0u64; 16];
    mask[cpu / 64] = 1 << (cpu % 64);
    // SAFETY: the mask has the given size.
    assert_eq!(unsafe { sched_setaffinity(0, 128, mask.as_ptr()) }, 0);
}

/// One thread runs on each. `CPUS=0,2,4` replaces the default, which is for an
/// i7-14700KF: P cores, E cores, then the second threads of the P cores.
pub fn cpus() -> Vec<usize> {
    match std::env::var("CPUS") {
        Ok(list) => list.split(',').map(|cpu| cpu.parse().unwrap()).collect(),
        Err(_) => ((0..8).map(|i| 2 * i))
            .chain(16..28)
            .chain((0..8).map(|i| 2 * i + 1))
            .collect(),
    }
}

/// Reproducible values from -1 to 1, multiplied by `scale`.
pub fn data(len: usize, mut x: u32, scale: f32) -> Vec<f32> {
    let next = |_| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        ((x % 2001) as f32 / 1000.0 - 1.0) * scale
    };
    (0..len).map(next).collect()
}

pub fn batch<'a>(shape: &[usize], x: &'a [f32], rows: usize, is_constant: bool) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape.to_vec()),
        data: BufferView::from_slice(x),
        rows,
        is_constant,
    }
}

pub fn output(y: &mut [f32], rows: usize) -> TensorBatchOutput<'_> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, [N]),
        data: MutableBufferView::from_slice(y),
        rows,
    }
}

/// Weights and biases of `layers` layers.
pub fn weights(layers: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..layers as u32)
        .map(|i| (data(N * N, 10 + i, 0.1), data(N, 50 + i, 1.0)))
        .collect()
}

/// Each layer is `1 / (1 + exp(-(x w + b)))`.
pub fn graph(layers: usize) -> Graph {
    let mut g = GraphBuilder::new();
    let any = || TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    };
    let mut x = g.input(any(), Cardinality::PerRow);
    for _ in 0..layers {
        let w = g.input(any(), Cardinality::Shared);
        let b = g.input(any(), Cardinality::Shared);
        let minus = g.scalar(DType::Float32, -1.0).unwrap();
        let one = g.scalar(DType::Float32, 1.0).unwrap();
        x = g.matmul(x, w).unwrap();
        x = g.binary(BinaryOp::Add, x, b).unwrap();
        x = g.binary(BinaryOp::Mul, x, minus).unwrap();
        x = g.unary(UnaryOp::Exp, x).unwrap();
        x = g.binary(BinaryOp::Add, x, one).unwrap();
        x = g.unary(UnaryOp::Reciprocal, x).unwrap();
    }
    g.finish([x]).unwrap()
}

/// The inputs of `graph`, in order.
pub fn inputs<'a>(
    x: &'a [f32],
    rows: usize,
    weights: &'a [(Vec<f32>, Vec<f32>)],
) -> Vec<TensorBatch<'a>> {
    let mut inputs = vec![batch(&[N], x, rows, false)];
    for (w, b) in weights {
        inputs.push(batch(&[N, N], w, rows, true));
        inputs.push(batch(&[N], b, rows, true));
    }
    inputs
}

pub fn descriptors(inputs: &[TensorBatch<'_>]) -> Vec<TensorDescriptor> {
    inputs
        .iter()
        .map(|input| input.descriptor.clone())
        .collect()
}

/// An output that threads fill in disjoint parts.
#[derive(Clone, Copy)]
pub struct Shared(*mut f32, usize);
// SAFETY: `part` leaves it to the caller that parts are disjoint.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(y: &mut [f32]) -> Self {
        Self(y.as_mut_ptr(), y.len() / N)
    }

    /// # Safety
    ///
    /// No other live slice may overlap these rows.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, row: usize, rows: usize) -> &mut [f32] {
        assert!(row + rows <= self.1);
        // SAFETY: in bounds, and disjoint as the caller guarantees.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(row * N), rows * N) }
    }
}

/// Runs batches on threads that are kept, each on one CPU if `pinned`. A batch
/// calls `work` for every part of `step` rows. `each` gets a function that
/// runs one batch and returns its time in milliseconds.
pub fn with_threads(
    cpus: &[usize],
    pinned: bool,
    rows: usize,
    step: usize,
    work: impl Fn(usize) + Sync,
    each: impl FnOnce(&mut dyn FnMut() -> f64),
) {
    let (begin, end) = (Barrier::new(cpus.len() + 1), Barrier::new(cpus.len() + 1));
    let (stop, next) = (AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for &cpu in cpus {
            let (begin, end, stop, next, work) = (&begin, &end, &stop, &next, &work);
            scope.spawn(move || {
                if pinned {
                    pin(cpu);
                }
                loop {
                    begin.wait();
                    if stop.load(Relaxed) {
                        break;
                    }
                    loop {
                        let row = next.fetch_add(step, Relaxed);
                        if row >= rows {
                            break;
                        }
                        work(row);
                    }
                    end.wait();
                }
            });
        }
        each(&mut || {
            next.store(0, Relaxed);
            begin.wait();
            let start = Instant::now();
            end.wait();
            start.elapsed().as_secs_f64() * 1e3
        });
        stop.store(true, Relaxed);
        begin.wait();
    });
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
