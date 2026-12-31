//! Closed-loop FIFO benchmark and cancellation checks on independent CUDA streams.
#[cfg(not(target_os = "linux"))]
fn main() {}
#[cfg(target_os = "linux")]
fn main() {
    bench::run();
}

#[cfg(target_os = "linux")]
mod bench {
    use cudarc::driver::CudaContext;
    use std::{
        sync::Barrier,
        thread,
        time::{Duration, Instant},
    };
    use tensor_engine_core::{
        BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
        TensorDescriptor, TensorError,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::{
        Cardinality, Graph, GraphBuilder, ResolvedGraph, ShapeConstraint, TensorType,
    };
    use tensor_engine_runtime::{Query, QueryQueue, QueryReport};

    const M: usize = 256;
    const N: usize = 1024;
    const BUDGET: usize = 4 * (M * N * 2 + N * N);

    fn graph(depth: usize) -> Graph {
        let mut b = GraphBuilder::new();
        let ty = || TensorType {
            dtype: DType::Float32,
            shape: ShapeConstraint::Unknown,
        };
        let mut x = b.input(ty(), Cardinality::PerRow);
        let w = b.input(ty(), Cardinality::Shared);
        for _ in 0..depth {
            x = b.matmul(x, w).unwrap();
        }
        b.finish([x]).unwrap()
    }

    struct Work {
        x: Vec<f32>,
        w: Vec<f32>,
        types: [TensorDescriptor; 2],
    }

    impl Work {
        fn execute(
            &self,
            q: &Query<'_, Device>,
            g: &ResolvedGraph<'_>,
            out: &mut [f32],
        ) -> Result<QueryReport, TensorError> {
            let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                descriptor: self.types[i].clone(),
                rows: M,
                is_constant: i == 1,
                data: BufferView::from_slice(if i == 0 { &self.x } else { &self.w }),
            });
            let mut outputs = [TensorBatchOutput {
                descriptor: g.output_descriptors()[0].clone(),
                rows: M,
                data: MutableBufferView::from_slice(out),
            }];
            q.execute(g, &inputs, &mut outputs, BUDGET)
        }
    }

    fn wait(mut ready: impl FnMut() -> bool) {
        let start = Instant::now();
        while !ready() {
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::yield_now();
        }
    }

    fn cancel(
        ctx: &CudaContext,
        queue: &QueryQueue<Device>,
        work: &Work,
        short: &ResolvedGraph<'_>,
    ) {
        let long = graph(1024);
        let g = long.resolve(&work.types).unwrap();
        let mut output = vec![0.; M * N];
        work.execute(&queue.query(), short, &mut output).unwrap();
        println!(
            "trial,submitted,waiting_ops,rejected,live_at_cancel,reserved_after,live_after,free_before,free_after,cancel_ns,recovered"
        );
        for trial in 0..5 {
            let before = ctx.mem_get_info().unwrap().0;
            let active = queue.query();
            let pending = queue.query();
            let (elapsed, live) = thread::scope(|scope| {
                let first = scope.spawn(|| work.execute(&active, &g, &mut vec![0.; M * N]));
                wait(|| queue.stats().running == 1);
                let second = scope.spawn(|| work.execute(&pending, short, &mut vec![0.; M * N]));
                wait(|| queue.stats().waiting == 1);
                assert_eq!(
                    work.execute(&queue.query(), short, &mut output)
                        .unwrap_err()
                        .code(),
                    ErrorCode::ResourceExhausted
                );
                assert!(pending.cancel());
                assert_eq!(
                    second.join().unwrap().unwrap_err().code(),
                    ErrorCode::Cancelled
                );
                assert_eq!(pending.submitted_ops(), 0);
                wait(|| active.submitted_ops() > 0);
                let live = queue.stats().live_bytes;
                assert!(live > 0);
                let start = Instant::now();
                assert!(active.cancel());
                assert_eq!(
                    first.join().unwrap().unwrap_err().code(),
                    ErrorCode::Cancelled
                );
                (start.elapsed().as_nanos(), live)
            });
            let after = ctx.mem_get_info().unwrap().0;
            let s = queue.stats();
            assert_eq!(
                (s.running, s.waiting, s.reserved_bytes, s.live_bytes),
                (0, 0, 0, 0)
            );
            assert_eq!((s.cancelled, s.rejected), (2 * (trial + 1), trial + 1));
            assert!(active.submitted_ops() < 1024);
            output.fill(f32::NAN);
            work.execute(&queue.query(), short, &mut output).unwrap();
            assert_eq!(output, work.x);
            println!(
                "{trial},{},0,1,{live},{},{},{before},{after},{elapsed},1",
                active.submitted_ops(),
                s.reserved_bytes,
                s.live_bytes
            );
        }
    }

    pub fn run() {
        let cancellation = std::env::args().any(|s| s == "--cancel");
        let mut w = vec![0f32; N * N];
        for i in 0..N {
            w[i * N + i] = 1.;
        }
        let work = Work {
            x: (0..M * N).map(|i| (i % 37) as f32 - 18.).collect(),
            w,
            types: [vec![N], vec![N, N]].map(|s| TensorDescriptor::new(DType::Float32, s)),
        };
        let graph = graph(4);
        let g = graph.resolve(&work.types).unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let lanes = if cancellation { 1 } else { 2 };
        let streams = (0..lanes)
            .map(|_| ctx.new_stream().unwrap())
            .collect::<Vec<_>>();
        if !cancellation {
            println!(
                "clients,worker,trial,start_ns,end_ns,wait_ns,query_peak,pool_peak,peak_reserved,peak_running,peak_waiting"
            );
        }
        for clients in [1, 2, 4, 8, 16, 32] {
            let devices = streams
                .iter()
                .map(|s| {
                    // SAFETY: streams belong to primary context 0 and outlive the queue.
                    unsafe { Device::with_external_stream(0, s.cu_stream()) }.unwrap()
                })
                .collect();
            let queue = QueryQueue::new(devices, lanes * BUDGET, if cancellation { 1 } else { 32 })
                .unwrap();
            if cancellation {
                return cancel(&ctx, &queue, &work, &g);
            }
            let barrier = Barrier::new(clients);
            let epoch = Instant::now();
            let worker = |id: usize| {
                let mut out = vec![0.; M * N];
                let mut samples = Vec::new();
                for _ in 0..3 {
                    work.execute(&queue.query(), &g, &mut out).unwrap();
                }
                assert_eq!(out, work.x);
                barrier.wait();
                for trial in 0..32 {
                    let q = queue.query();
                    let start = epoch.elapsed().as_nanos();
                    let report = work.execute(&q, &g, &mut out).unwrap();
                    let end = epoch.elapsed().as_nanos();
                    assert_eq!(report.resources.uploaded_bytes, 4 * (M * N + N * N));
                    assert_eq!(report.resources.downloaded_bytes, 4 * M * N);
                    samples.push((
                        id,
                        trial,
                        start,
                        end,
                        report.wait.as_nanos(),
                        report.resources.peak_bytes,
                    ));
                }
                assert_eq!(out, work.x);
                samples
            };
            let samples = thread::scope(|scope| {
                let worker = &worker;
                let threads = (0..clients)
                    .map(|i| scope.spawn(move || worker(i)))
                    .collect::<Vec<_>>();
                threads
                    .into_iter()
                    .flat_map(|t| t.join().unwrap())
                    .collect::<Vec<_>>()
            });
            let s = queue.stats();
            assert_eq!(
                (
                    s.running,
                    s.waiting,
                    s.reserved_bytes,
                    s.live_bytes,
                    s.rejected
                ),
                (0, 0, 0, 0, 0)
            );
            assert!(
                s.peak_bytes <= s.peak_reserved_bytes && s.peak_reserved_bytes <= lanes * BUDGET
            );
            for (id, trial, start, end, wait, peak) in samples {
                println!(
                    "{clients},{id},{trial},{start},{end},{wait},{peak},{},{},{},{}",
                    s.peak_bytes, s.peak_reserved_bytes, s.peak_running, s.peak_waiting
                );
            }
        }
    }
}
