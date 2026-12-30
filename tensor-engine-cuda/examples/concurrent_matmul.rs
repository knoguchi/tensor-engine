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
    use tensor_engine_runtime::{DeviceSession, MatmulSharing};
    type Sample = (u128, u128, usize, usize, usize, usize, usize);
    fn run(
        model: Arc<tensor_engine_runtime::CostModel>,
        barrier: &Barrier,
        epoch: Instant,
        id: usize,
        count: usize,
        (m, k, n): (usize, usize, usize),
        budget: usize,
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
            session
                .execute(
                    &resolved,
                    &inputs,
                    &[None, Some([id as u8; 16])],
                    &mut out,
                    budget,
                )
                .unwrap();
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
    let text = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let train = std::env::args().any(|s| s == "--train");
    let text = if train {
        text.lines()
            .filter(|line| {
                !matches!(
                    line.split_whitespace().next(),
                    Some("joined" | "pack" | "start" | "load")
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
                            // Pin a candidate for calibration only. A one-row
                            // losing trial disables sharing for the GPU control.
                            costs.matmul_sharing(
                                (m, k, n),
                                budget,
                                true,
                                MatmulSharing {
                                    cpu_ns: u64::MAX,
                                    device_ns: u64::MAX,
                                    worker_ns: 0,
                                },
                            );
                            costs.matmul_sharing_trials(
                                (m, k, n),
                                budget,
                                true,
                                probe.max(1),
                                &[if probe == 0 { u64::MAX } else { 1 }],
                            );
                        }
                        let costs = Arc::new(costs);
                        let barrier = Barrier::new(width);
                        let barrier = &barrier;
                        std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for id in 0..width {
                                let model = costs.clone();
                                handles.push(scope.spawn(move || {
                                    run(model, barrier, epoch, id, count, (m, k, n), budget)
                                }));
                            }
                            for (id, h) in handles.into_iter().enumerate() {
                                for (trial, (start, end, cpu, up, down, peak, panels)) in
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
