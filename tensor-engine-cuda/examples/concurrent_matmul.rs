//! Closed-loop sessions on one CUDA device. See benchmarks/performance.
#[cfg(target_os = "linux")]
#[path = "support/calibration.rs"]
mod calibration;
#[cfg(target_os = "linux")]
fn main() {
    use std::sync::{Arc, Barrier};
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::{DeviceSession, MatmulSharing, SharedDeviceBudget};
    type Sample = (u128, u128, usize, usize, usize, usize, usize, u128);
    fn run(
        model: Arc<tensor_engine_runtime::CostModel>,
        barrier: &Barrier,
        epoch: Instant,
        id: usize,
        count: usize,
        (m, k, n): (usize, usize, usize),
        (budget, pool): (usize, Option<&SharedDeviceBudget>),
    ) -> Vec<Sample> {
        let mut gpu = tensor_engine_cuda::Device::new().unwrap();
        let mut session = DeviceSession::new(&mut gpu);
        session.set_matmul_tiling(true);
        session.set_tile_pipeline(true);
        session.set_profiling(true);
        session.set_cost_model(Some(model));
        let graph: tensor_engine_ir::Graph =
            "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
                .parse()
                .unwrap();
        let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
        let resolved = graph.resolve(&types).unwrap();
        let values = [m * k, k * n].map(|len| {
            (0..len)
                .map(|i| (((i * 397 + id) % 23) as f32 - 11.) / 512.)
                .collect::<Vec<_>>()
        });
        let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows: m,
            is_constant: i == 1,
            data: BufferView::from_slice(&values[i]),
        });
        let mut result = vec![0f32; m * n];
        let desc = resolved.output_descriptors()[0].clone();
        let mut samples = Vec::with_capacity(count);
        barrier.wait();
        for trial in 0..count {
            if trial == 2 {
                barrier.wait();
            }
            let mut out = [TensorBatchOutput {
                descriptor: desc.clone(),
                rows: m,
                data: MutableBufferView::from_slice(&mut result),
            }];
            let begin = epoch.elapsed().as_nanos();
            let keys = [None, Some([id as u8; 16])];
            let waited = if let Some(pool) = pool {
                session
                    .execute_shared(&resolved, &inputs, &keys, &mut out, budget, pool)
                    .unwrap()
                    .waited
                    .as_nanos()
            } else {
                session
                    .execute(&resolved, &inputs, &keys, &mut out, budget)
                    .unwrap();
                0
            };
            let end = epoch.elapsed().as_nanos();
            let op = &session.profile()[0];
            samples.push((
                begin,
                end,
                op.shared_cpu_rows,
                op.uploaded,
                op.downloaded,
                session.resources().peak_bytes,
                session.worker_stats().packed_bytes,
                waited,
            ));
        }
        barrier.wait();
        let mut reference = vec![0f32; m * n];
        tensor_engine_runtime::execute(
            &resolved,
            &inputs,
            &mut [TensorBatchOutput {
                descriptor: desc,
                rows: m,
                data: MutableBufferView::from_slice(&mut reference),
            }],
        )
        .unwrap();
        assert_eq!(result, reference);
        samples
    }
    fn pin(
        costs: &mut tensor_engine_runtime::CostModel,
        shape: (usize, usize, usize),
        budget: usize,
        probe: usize,
    ) {
        // Pin a candidate for calibration only. A one-row
        // losing trial disables sharing for the GPU control.
        costs.matmul_sharing(
            shape,
            budget,
            true,
            MatmulSharing {
                cpu_ns: u64::MAX,
                device_ns: u64::MAX,
                worker_ns: 0,
            },
        );
        costs.matmul_sharing_trials(
            shape,
            budget,
            true,
            probe.max(1),
            &[if probe == 0 { u64::MAX } else { 1 }],
        );
    }
    let text = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let mixed = std::env::args().any(|s| s == "--mixed");
    let train = std::env::args().any(|s| s == "--train");
    let text = if train {
        text.lines()
            .filter(|line| {
                !matches!(
                    line.split_whitespace().next(),
                    Some("joined" | "pack" | "start" | "load" | "mix")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        text
    };
    // Isolate one shape for repeated paired comparisons without a full sweep.
    let case = std::env::args().find_map(|s| {
        let values = s.strip_prefix("--case=")?;
        Some(
            values
                .split(',')
                .map(|v| v.parse::<usize>().unwrap())
                .collect::<Vec<_>>(),
        )
    });
    if let Some(v) = &case {
        assert_eq!(v.len(), 4, "expected sessions,M,K,budget_bytes");
    }
    let trace = std::env::args().any(|s| s == "--trace");
    let count = if trace { 5 } else { 11 };
    let epoch = Instant::now();
    let divisor = std::env::args().find_map(|s| {
        s.strip_prefix("--pool=")
            .map(|v| v.parse::<usize>().unwrap())
    });
    if let Some(d) = divisor {
        assert!(mixed && !train && d > 0);
    }
    if mixed {
        let extra = if divisor.is_some() {
            ",capacity,reserved,wait_ns"
        } else {
            ""
        };
        println!(
            "sessions,pair,room,probe,m,k,n,budget,session,trial,start,end,cpu,h2d,d2h,peak,panels{extra}"
        );
        for width in [2, 4, 8] {
            for (pair, shapes) in [
                [(512, 2048), (2048, 2048)],
                [(512, 1024), (512, 2048)],
                [(512, 1024), (2048, 2048)],
                [(512, 2048), (2048, 1024)],
            ]
            .into_iter()
            .enumerate()
            {
                for room in [0, 1] {
                    let jobs = shapes.map(|(m, k)| {
                        let n = 1024;
                        let budget = if room == 0 {
                            2 * k * n
                        } else {
                            4 * k * n + 2 * m * (k + n)
                        };
                        ((m, k, n), budget)
                    });
                    for probe in 0..if train { 4 } else { 1 } {
                        let mut model = calibration::read(&text, None);
                        if train {
                            for (i, &(shape, budget)) in jobs.iter().enumerate() {
                                let rows = if probe & (1 << i) == 0 {
                                    0
                                } else {
                                    shape.0.min(1024) / 4
                                };
                                pin(&mut model, shape, budget, rows);
                            }
                        }
                        let total = width / 2 * (jobs[0].1 + jobs[1].1);
                        let capacity =
                            divisor.map_or(total, |d| (total / d).max(jobs[0].1.max(jobs[1].1)));
                        let pool = divisor.map(|_| SharedDeviceBudget::new(capacity));
                        let pool = pool.as_ref();
                        let model = Arc::new(model);
                        let barrier = Barrier::new(width);
                        let barrier = &barrier;
                        std::thread::scope(|scope| {
                            let handles: Vec<_> = (0..width)
                                .map(|id| {
                                    let model = model.clone();
                                    let (shape, budget) = jobs[id % 2];
                                    scope.spawn(move || {
                                        run(model, barrier, epoch, id, count, shape, (budget, pool))
                                    })
                                })
                                .collect();
                            for (id, h) in handles.into_iter().enumerate() {
                                let ((m, k, n), budget) = jobs[id % 2];
                                for (trial, (start, end, cpu, up, down, peak, panels, waited)) in
                                    h.join().unwrap().into_iter().enumerate()
                                {
                                    assert!(peak <= budget && down == 4 * (m - cpu) * n);
                                    if train {
                                        assert_eq!(
                                            cpu,
                                            if probe & (1 << (id % 2)) == 0 {
                                                0
                                            } else {
                                                m.min(1024) / 4
                                            }
                                        );
                                    }
                                    let extra = pool.map_or_else(String::new, |p| {
                                        let (used, peak) = p.usage();
                                        assert!(used == 0 && peak <= capacity);
                                        format!(",{capacity},{peak},{waited}")
                                    });
                                    println!(
                                        "{width},{pair},{room},{probe},{m},{k},{n},{budget},{id},{trial},{start},{end},{cpu},{up},{down},{peak},{panels}{extra}"
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }
        return;
    }
    println!("sessions,m,k,n,budget,probe,session,trial,start,end,cpu,h2d,d2h,peak,panels");
    for width in [1, 2, 4, 8] {
        if train && width == 1 {
            continue;
        }
        for k in [1024usize, 2048] {
            let n = 1024;
            for m in [512, 2048] {
                for budget in [2 * k * n, 4 * k * n + 2 * m * (k + n)] {
                    if case
                        .as_ref()
                        .is_some_and(|v| v.as_slice() != [width, m, k, budget])
                    {
                        continue;
                    }
                    let probes: &[usize] = if !train {
                        &[0]
                    } else if m == 512 {
                        &[0, 64, 128, 256]
                    } else {
                        &[0, 64, 128, 256, 512]
                    };
                    for &probe in probes {
                        let mut costs = calibration::read(&text, None);
                        if train {
                            pin(&mut costs, (m, k, n), budget, probe);
                        }
                        let costs = Arc::new(costs);
                        let barrier = Barrier::new(width);
                        let barrier = &barrier;
                        std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for id in 0..width {
                                let model = costs.clone();
                                handles.push(scope.spawn(move || {
                                    run(model, barrier, epoch, id, count, (m, k, n), (budget, None))
                                }));
                            }
                            for (id, h) in handles.into_iter().enumerate() {
                                for (trial, (start, end, cpu, up, down, peak, panels, _)) in
                                    h.join().unwrap().into_iter().enumerate()
                                {
                                    assert!(peak <= budget && down == 4 * (m - cpu) * n);
                                    if train {
                                        assert_eq!(cpu, probe);
                                    }
                                    println!(
                                        "{width},{m},{k},{n},{budget},{probe},{id},{trial},{start},{end},{cpu},{up},{down},{peak},{panels}"
                                    );
                                }
                            }
                        });
                    }
                }
            }
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
