//! Paired oversized products. Time host-output calls separately from profiling.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::sync::Arc;
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::DeviceSession;
    use tensor_engine_runtime::{CostModel, MatmulSharing, Operation};
    // Optional #81 calibration from benchmarks/performance/placement.py.
    let probe = std::env::args().find_map(|s| {
        s.strip_prefix("--probe=")
            .map(|v| v.parse::<usize>().unwrap())
    });
    let costs = std::env::args()
        .skip(1)
        .find(|arg| !arg.starts_with("--"))
        .map(|path| {
            let mut model = CostModel::default();
            for line in std::fs::read_to_string(path).expect("calibration").lines() {
                let fields = line.split_whitespace().collect::<Vec<_>>();
                let number = |i: usize| fields[i].parse::<usize>().unwrap();
                match fields[0] {
                    "matmul" => model.operation(
                        Operation::MatMul,
                        (number(1), number(2), number(3)),
                        number(4) as u64,
                        number(5) as u64,
                    ),
                    "start" => model.matmul_worker_start(number(1) as u64),
                    "pack" => model.matmul_packing((number(1), number(2)), number(3) as u64),
                    "joined" => model.matmul_sharing_trials(
                        (number(1), number(2), number(3)),
                        number(4),
                        true,
                        number(5),
                        &fields[6..]
                            .iter()
                            .map(|v| v.parse().unwrap())
                            .collect::<Vec<_>>(),
                    ),
                    "worker" if probe.is_none_or(|r| r == number(1)) => {
                        model.matmul_worker((number(1), number(2), number(3)), number(4) as u64)
                    }
                    "share" => model.matmul_sharing(
                        (number(1), number(2), number(3)),
                        number(4),
                        true,
                        MatmulSharing {
                            cpu_ns: number(5) as u64,
                            device_ns: number(6) as u64,
                            worker_ns: number(7) as u64,
                        },
                    ),
                    "upload" => model.upload(number(1), number(2) as u64),
                    "download" => model.download(number(1), number(2) as u64),
                    _ => (),
                }
            }
            Arc::new(model)
        });
    let phases = std::env::args().any(|s| s == "--phases");
    let keyed = std::env::args().any(|s| s == "--keyed");
    let pipeline = std::env::args().any(|s| s == "--pipeline");
    let trace = std::env::args().any(|s| s == "--trace");
    let mut gpu = tensor_engine_cuda::Device::new()?;
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))".parse()?;
    println!(
        "m,k,n,budget,tiled,trial,ns,peak,h2d,d2h,error,cpu_rows,starts,calls,packs,hits,host_peak,cold_ns"
    );
    for (k, n) in [(1024usize, 1024usize), (2048, 1024)] {
        let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
        let resolved = graph.resolve(&types)?;
        for m in [64, 512, 2048] {
            let values = [m * k, k * n].map(|len| {
                (0..len)
                    .map(|i| ((i.wrapping_mul(397) % 23) as f32 - 11.) / 512.)
                    .collect::<Vec<_>>()
            });
            let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows: m,
                is_constant: i == 1,
                data: BufferView::from_slice(&values[i]),
            });
            let mut reference = vec![0f32; m * n];
            let mut result = reference.clone();
            if costs.is_some() {
                tensor_engine_runtime::execute(
                    &resolved,
                    &inputs,
                    &mut [TensorBatchOutput {
                        descriptor: resolved.output_descriptors()[0].clone(),
                        rows: m,
                        data: MutableBufferView::from_slice(&mut reference),
                    }],
                )?;
            }
            let full = 4 * (m * k + k * n + m * n);
            for budget in [2 * k * n, 4 * k * n + 4 * (m / 2) * (k + n), full] {
                if probe.is_some_and(|r| r >= m || budget == full) {
                    continue;
                }
                let mut session = DeviceSession::new(&mut gpu);
                session.set_tile_pipeline(pipeline);
                session.set_cost_model(costs.clone());
                // Keep full-budget controls unkeyed to preserve GPU uploads.
                let keys = [None, Some([1; 16])];
                let keys = if keyed && budget < full {
                    &keys[..]
                } else {
                    &[]
                };
                let mut cold = [0; 2];
                let mut metrics = [(0, 0, 0, 0); 2];
                'calls: for trial in 0..if trace { 4 } else { 11 } {
                    for mode in [trial % 2, 1 - trial % 2] {
                        if costs.is_some() && mode == 0 {
                            continue;
                        }
                        session.set_matmul_tiling(mode == 1);
                        let profile = trial == 0 || (phases && trial == 1);
                        session.set_profiling(profile);
                        result.fill(f32::NAN);
                        let mut out = [TensorBatchOutput {
                            descriptor: resolved.output_descriptors()[0].clone(),
                            rows: m,
                            data: MutableBufferView::from_slice(&mut result),
                        }];
                        let start = Instant::now();
                        session.execute(&resolved, &inputs, keys, &mut out, budget)?;
                        let ns = start.elapsed().as_nanos();
                        let peak = session.resources().peak_bytes;
                        assert!(peak <= budget);
                        if profile {
                            if trial == 0 {
                                cold[mode] = ns;
                            }
                            if mode == 0 && budget < full {
                                reference.copy_from_slice(&result);
                            }
                            let op = &session.profile()[0];
                            if probe.is_some() && op.shared_cpu_rows == 0 {
                                break 'calls;
                            }
                            assert_eq!(op.on_device, mode == 1 || budget == full);
                            // Full GPU products export after the per-op profile ends.
                            let export = if budget == full { 4 * m * n } else { 0 };
                            metrics[mode] = (
                                peak,
                                op.uploaded,
                                op.downloaded + export,
                                op.shared_cpu_rows,
                            );
                        }
                        let mut error = 0f32;
                        for (&a, &b) in result.iter().zip(&reference) {
                            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.));
                            error = error.max((a - b).abs());
                        }
                        if phases || trial >= 2 {
                            let (expected, up, down, cpu_rows) = metrics[mode];
                            assert_eq!(peak, expected);
                            let s = session.worker_stats();
                            println!(
                                "{m},{k},{n},{budget},{mode},{trial},{ns},{peak},{up},{down},{error},{cpu_rows},{},{},{},{},{},{}",
                                s.starts, s.calls, s.packs, s.hits, s.peak_packed_bytes, cold[mode]
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
