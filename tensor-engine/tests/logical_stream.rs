//! Identical ordered stream and fault injection on CPU and strict GPU plans.
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{resources::WorkerId, streaming::*};

const STAGE: Stage = Stage {
    execution: 3,
    stage: 2,
    snapshot: 9,
};
const WINDOW: Window = Window {
    rows: 1031,
    tile_rows: 64,
    input_width: 8,
    output_width: 12,
    max_tasks: 8,
    bytes: 8192,
};
const ATTEMPT: Attempt = Attempt {
    generation: 1,
    number: 1,
    worker: WorkerId {
        node: 1,
        incarnation: 1,
    },
};

fn failure(message: &str) -> TensorError {
    TensorError::new(ErrorCode::Internal, message)
}
fn value(i: u64) -> f32 {
    (i % 127) as f32 - 63.
}
#[derive(Default)]
struct Generator {
    reads: usize,
    blocked: bool,
}
impl Source<f32> for Generator {
    fn read(&mut self, t: Task, x: &mut [f32]) -> Result<Readiness, TensorError> {
        assert_eq!(t.stage, STAGE);
        self.reads += 1;
        if self.blocked {
            return Ok(Readiness::Pending);
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v = value(t.start * 8 + i as u64);
        }
        Ok(Readiness::Ready)
    }
}
struct Ledger {
    active: Attempt,
    end: u64,
    commits: usize,
    blocked: bool,
}
impl Sink<f32> for Ledger {
    fn cursor(&mut self, s: Stage, a: Attempt) -> Result<u64, TensorError> {
        if self.active != a || s != STAGE {
            return Err(failure("fenced"));
        }
        Ok(self.end)
    }
    fn commit(&mut self, t: Task, a: Attempt, y: &[f32]) -> Result<Readiness, TensorError> {
        assert_eq!(self.cursor(t.stage, a)?, t.start);
        if self.blocked {
            return Ok(Readiness::Pending);
        }
        assert_eq!(y.len() as u64, (t.end - t.start) * 12);
        for (i, out) in y.as_chunks::<3>().0.iter().enumerate() {
            let idx = t.start * 8 + 2 * i as u64;
            let (x, y) = (value(idx), value(idx + 1));
            assert_eq!(*out, [x, y, 2. * x - y]);
        }
        self.end = t.end;
        self.commits += 1;
        if self.commits == 1 || self.commits == 4 {
            return Err(failure("lost acknowledgement"));
        }
        Ok(Readiness::Ready)
    }
}

fn verify(mut compute: impl FnMut(Task, &[f32], &mut [f32]) -> Result<(), TensorError>) {
    let mut source = Generator {
        blocked: true,
        ..Default::default()
    };
    let mut sink = Ledger {
        active: ATTEMPT,
        end: 0,
        commits: 0,
        blocked: true,
    };
    let mut run = Stream::new(STAGE, ATTEMPT, WINDOW).unwrap();
    assert_eq!((run.slots(), run.payload_bytes()), (2, 8192));
    let mut calls = 0;
    let mut execute = |t: Task, x: &[f32], y: &mut [f32]| {
        calls += 1;
        compute(t, x, y)
    };
    for _ in 0..32 {
        assert_eq!(
            run.step(&mut source, &mut sink, &mut execute).unwrap(),
            Step::WaitingForSource
        );
        assert_eq!(run.in_flight(), 0);
    }
    source.blocked = false;
    for _ in 0..run.slots() {
        assert!(matches!(
            run.step(&mut source, &mut sink, &mut execute),
            Ok(Step::Produced(_))
        ));
    }
    let reads = source.reads;
    for _ in 0..64 {
        assert_eq!(
            run.step(&mut source, &mut sink, &mut execute).unwrap(),
            Step::WaitingForSink
        );
        assert_eq!(run.in_flight(), 2);
        assert_eq!(source.reads, reads);
    }
    sink.blocked = false;
    let mut losses = 0;
    for _ in 0..100 {
        match run.step(&mut source, &mut sink, &mut execute) {
            Err(e) => {
                assert_eq!(e, failure("lost acknowledgement"));
                losses += 1;
                if losses == 2 {
                    sink.active.number += 1;
                    sink.active.worker.incarnation += 1;
                    assert_eq!(
                        run.step(&mut source, &mut sink, &mut execute),
                        Err(failure("fenced"))
                    );
                    run = Stream::new(STAGE, sink.active, WINDOW).unwrap();
                }
            }
            Ok(Step::Finished) => break,
            Ok(_) => {}
        }
    }
    assert_eq!(
        (sink.end, sink.commits, losses, run.in_flight()),
        (1031, 17, 2, 0)
    );
    let mut restart = Stream::new(STAGE, sink.active, WINDOW).unwrap();
    assert_eq!(
        restart.step(&mut source, &mut sink, &mut execute).unwrap(),
        Step::Finished
    );
    assert_eq!(calls, 18); // one uncommitted prefetched tile replayed
    println!(
        "rows={} outputs={} commits={} computes={calls} losses={losses} source_stalls=32 sink_stalls=64 payload={}",
        sink.end,
        sink.end * 12,
        sink.commits,
        run.payload_bytes()
    );
}

fn product(
    mut execute: impl FnMut(
        &tensor_engine_ir::ResolvedGraph<'_>,
        &[TensorBatch<'_>],
        &mut [TensorBatchOutput<'_>],
        usize,
    ) -> Result<(), TensorError>,
) {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
        .parse()
        .unwrap();
    let desc = |s| TensorDescriptor::new(DType::Float32, s);
    let resolved = graph.resolve(&[desc([4, 2]), desc([2, 3])]).unwrap();
    let w = [1f32, 0., 2., 0., 1., -1.];
    verify(|t, x, y| {
        let rows = (t.end - t.start) as usize;
        let inputs = [
            TensorBatch {
                descriptor: desc([4, 2]),
                rows,
                is_constant: false,
                data: BufferView::from_slice(x),
            },
            TensorBatch {
                descriptor: desc([2, 3]),
                rows,
                is_constant: true,
                data: BufferView::from_slice(&w),
            },
        ];
        let mut outputs = [TensorBatchOutput {
            descriptor: desc([4, 3]),
            rows,
            data: MutableBufferView::from_slice(y),
        }];
        execute(&resolved, &inputs, &mut outputs, rows)
    });
}

#[test]
fn cpu() {
    product(|g, x, y, _| tensor_engine_runtime::execute(g, x, y));
}

#[cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
mod hardware {
    use super::*;
    use tensor_engine_runtime::{Device, DeviceSession};
    fn strict(mut gpu: impl Device) {
        let mut session = DeviceSession::new(&mut gpu);
        let mut peak = 0;
        product(|g, x, y, rows| {
            let mut plan = session.prepare_backend(g, x, rows, 1 << 20)?;
            plan.require_device()?;
            plan.execute(x, y, true)?;
            drop(plan);
            peak = peak.max(session.resources().peak_bytes);
            Ok(())
        });
        println!("gpu_peak={peak}");
    }
    #[test]
    #[ignore = "requires a physical GPU"]
    fn device() {
        #[cfg(target_os = "macos")]
        strict(tensor_engine_metal::Device::new().unwrap());
        #[cfg(target_os = "linux")]
        {
            let ctx = cudarc::driver::CudaContext::new(0).unwrap();
            println!("{}", ctx.name().unwrap());
            if ctx.compute_capability().unwrap() == (6, 1) {
                strict(tensor_engine_cuda::PascalDevice::new().unwrap());
            } else {
                strict(tensor_engine_cuda::Device::new().unwrap());
            }
        }
    }
}

#[test]
fn resume_near_one_pib_and_drain_when_source_stalls() {
    // 2^45 rows of eight f32 values. Only generate the final two tiles.
    let rows = 1u64 << 45;
    let mut run = Stream::new(STAGE, ATTEMPT, Window { rows, ..WINDOW }).unwrap();
    let mut source = Generator::default();
    let mut sink = Ledger {
        active: ATTEMPT,
        end: rows - 128,
        commits: 10,
        blocked: false,
    };
    let compute = |_: Task, x: &[f32], y: &mut [f32]| {
        for (pair, out) in x.as_chunks::<2>().0.iter().zip(y.as_chunks_mut::<3>().0) {
            *out = [pair[0], pair[1], 2. * pair[0] - pair[1]];
        }
        Ok(())
    };
    let t = Task {
        stage: STAGE,
        start: rows - 128,
        end: rows - 64,
    };
    assert_eq!(run.payload_bytes(), 8192);
    assert_eq!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::Produced(t))
    );
    source.blocked = true;
    assert_eq!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::Delivered(t))
    );
    assert_eq!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::WaitingForSource)
    );
    source.blocked = false;
    assert!(matches!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::Produced(_))
    ));
    assert!(matches!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::Delivered(_))
    ));
    assert_eq!(
        run.step(&mut source, &mut sink, compute),
        Ok(Step::Finished)
    );
    assert_eq!(sink.end, rows);
}

#[test]
fn compute_retry_keeps_input_and_invalid_cursor_prevents_reads() {
    let mut run = Stream::new(STAGE, ATTEMPT, WINDOW).unwrap();
    let mut source = Generator::default();
    let mut sink = Ledger {
        active: ATTEMPT,
        end: 7,
        commits: 0,
        blocked: false,
    };
    assert!(
        run.step(&mut source, &mut sink, |_, _, _| unreachable!())
            .is_err()
    );
    assert_eq!(source.reads, 0);
    sink.end = 0;
    assert!(
        run.step(&mut source, &mut sink, |_, _, _| Err(failure("compute")))
            .is_err()
    );
    assert_eq!(run.in_flight(), 1);
    assert!(matches!(
        run.step(&mut source, &mut sink, |_, input, output| {
            assert_eq!(input[0], value(0));
            output.fill(0.);
            Ok(())
        }),
        Ok(Step::Produced(_))
    ));
    assert_eq!(source.reads, 1);
}

#[test]
fn budget_and_empty_stream() {
    let make = |config| Stream::<f32, f32>::new(STAGE, ATTEMPT, config);
    assert!(
        make(Window {
            bytes: 5119,
            ..WINDOW
        })
        .is_err()
    );
    assert_eq!(
        make(Window {
            bytes: 5120,
            ..WINDOW
        })
        .unwrap()
        .slots(),
        1
    );
    assert!(
        make(Window {
            output_width: usize::MAX,
            ..WINDOW
        })
        .is_err()
    );
    assert!(
        make(Window {
            tile_rows: 0,
            ..WINDOW
        })
        .is_err()
    );
    let mut empty = make(Window {
        rows: 0,
        bytes: 0,
        ..WINDOW
    })
    .unwrap();
    let mut source = Generator::default();
    let mut sink = Ledger {
        active: ATTEMPT,
        end: 0,
        commits: 0,
        blocked: false,
    };
    assert_eq!(
        empty.step(&mut source, &mut sink, |_, _, _| unreachable!()),
        Ok(Step::Finished)
    );
    assert_eq!(source.reads, 0);
}
