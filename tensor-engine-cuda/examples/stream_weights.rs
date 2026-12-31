//! Compare M/N tiling with streamed K panels. --large needs > 16 GiB free RAM.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::DeviceSession;
    let large = std::env::args().any(|a| a == "--large");
    let pipeline = std::env::args().any(|a| a == "--pipeline");
    let auto = std::env::args().find_map(|s| {
        s.strip_prefix("--auto=")
            .map(|path| std::sync::Arc::new(calibration(path)))
    });
    let pressure = std::env::args().any(|a| a == "--pressure");
    let trace = std::env::args().any(|a| a == "--trace");
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))".parse()?;
    let shapes: &[(usize, usize, usize)] = if large {
        &[(4, 65537, 65536)]
    } else {
        &[(1, 65537, 257), (8, 8193, 1024), (128, 4097, 2048)]
    };
    if pressure {
        println!(
            "m,k,n,budget,sessions,worker,tid,trial,active,mode,ns,h2d,d2h,peak,pinned_before,pinned_after,error"
        );
    } else {
        println!("m,k,n,budget,trial,mode,ns,h2d,d2h,peak,error");
    }
    for &(m, k, n) in shapes {
        let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
        let g = graph.resolve(&types)?;
        // Periodic columns give an independent exact integer oracle even
        // when the real dense weight exceeds physical VRAM.
        let x: Vec<_> = (0..m * k).map(|i| (i % 5) as f32 - 2.).collect();
        let patterns: Vec<_> = (0..7)
            .map(|p| {
                (0..n)
                    .map(|j| ((p + j) % 7) as f32 - 3.)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut w = vec![0f32; k * n];
        for (p, line) in w.chunks_exact_mut(n).enumerate() {
            line.copy_from_slice(&patterns[p % 7]);
        }
        let mut expected = vec![[0i32; 7]; m];
        for i in 0..m {
            for p in 0..k {
                for (j, value) in expected[i].iter_mut().enumerate() {
                    *value += x[i * k + p] as i32 * (((p + j) % 7) as i32 - 3);
                }
            }
        }
        if pressure {
            let model = auto.as_ref().expect("--pressure requires --auto=path");
            let pair = std::env::args().any(|a| a == "--pair");
            for mib in if large { [512, 1024] } else { [4, 16] } {
                run_group(
                    model,
                    [m, k, n],
                    mib << 20,
                    if pair { 2 } else { 1 },
                    if large && pair && mib == 1024 {
                        4
                    } else if large || trace {
                        2
                    } else {
                        7
                    },
                    [&x, &w],
                    &expected,
                );
            }
            continue;
        }
        let inputs = [&x, &w].map(|v| BufferView::from_slice(v));
        let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows: m,
            is_constant: i == 1,
            data: inputs[i],
        });
        let mut result = vec![0f32; m * n];
        for mib in if large { [512, 1024] } else { [4, 16] } {
            let budget = mib << 20;
            let mut gpu = tensor_engine_cuda::Device::new()?;
            assert!(gpu.has_cublas());
            let mut session = DeviceSession::new(&mut gpu);
            session.set_matmul_tiling(true);
            session.set_tile_pipeline(true);
            session.set_cost_model(auto.clone());
            for trial in 0..if trace {
                1
            } else if large {
                2
            } else {
                7
            } {
                for mode in [trial % 2, 1 - trial % 2] {
                    if (pipeline || trace || auto.is_some()) && mode == 0 {
                        continue;
                    }
                    if auto.is_none() {
                        session.set_k_pipeline(pipeline);
                    }
                    session.set_k_tiling(mode == 1);
                    result.fill(f32::NAN);
                    let mut out = [TensorBatchOutput {
                        descriptor: g.output_descriptors()[0].clone(),
                        rows: m,
                        data: MutableBufferView::from_slice(&mut result),
                    }];
                    let start = std::time::Instant::now();
                    session.execute(&g, &inputs, &[], &mut out, budget)?;
                    let ns = start.elapsed().as_nanos();
                    let s = session.resources();
                    assert!(s.peak_bytes <= budget);
                    assert_eq!(s.downloaded_bytes, m * n * 4);
                    assert!(s.uploaded_bytes >= 4 * (m * k + k * n));
                    if mode == 1 {
                        assert_eq!(s.uploaded_bytes, 4 * (m * k + k * n));
                    }
                    for (i, &v) in result.iter().enumerate() {
                        assert_eq!(v, expected[i / n][i % n % 7] as f32, "index {i}");
                    }
                    println!(
                        "{m},{k},{n},{budget},{trial},{},{ns},{},{},{},0",
                        if s.k_pipelines > 0 { 2 } else { mode },
                        s.uploaded_bytes,
                        s.downloaded_bytes,
                        s.peak_bytes
                    );
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn calibration(path: &str) -> tensor_engine_runtime::CostModel {
    use std::collections::BTreeMap;
    let mut rows = BTreeMap::new();
    let mut model = tensor_engine_runtime::CostModel::default();
    let csv = std::fs::read_to_string(path).unwrap();
    for line in csv.lines().skip(1) {
        let mut fields = line.split(',');
        let kind = fields.next().unwrap();
        let size = fields.next().unwrap().parse::<usize>().unwrap();
        let mut times = fields.map(|s| s.parse::<u64>().unwrap());
        let [low, mid, high] = std::array::from_fn(|_| times.next().unwrap());
        match kind {
            "pageable" => model.k_panel_upload(size, low),
            "gemm" => {
                rows.insert((kind, size), mid);
            }
            _ => {
                rows.insert((kind, size), high);
            }
        }
    }
    for (&(kind, size), &stage) in &rows {
        if kind == "stage" {
            model.k_panel_staging(size, stage, rows[&("pinned", size)], rows[&("joint", size)]);
        }
    }
    model.k_panel_compute(rows[&("gemm", 1)], 1024u64.pow(3), rows[&("gemm", 1024)]);
    if let Some(path) =
        std::env::args().find_map(|a| a.strip_prefix("--allocation=").map(str::to_owned))
    {
        for line in std::fs::read_to_string(path).unwrap().lines().skip(1) {
            let f: Vec<_> = line.split(',').collect();
            assert_eq!(f[0], "allocation");
            model.k_panel_allocation(f[1].parse().unwrap(), f[3].parse().unwrap());
        }
    }
    if let Some(path) =
        std::env::args().find_map(|a| a.strip_prefix("--contended=").map(str::to_owned))
    {
        let data = std::fs::read_to_string(path).unwrap();
        let mut pair = BTreeMap::new();
        for line in data.lines().skip(1) {
            let f: Vec<_> = line.split(',').collect();
            let bytes = f[1].parse::<usize>().unwrap();
            let time = f[if f[0] == "pageable" { 2 } else { 4 }]
                .parse::<u64>()
                .unwrap();
            let entry = pair.entry((f[0], bytes)).or_insert((0u64, 0));
            entry.0 += time;
            entry.1 += 1;
        }
        let avg = |key| {
            let (sum, count) = pair[&key];
            assert_eq!(count, 2);
            sum / count
        };
        for &(kind, size) in pair.keys() {
            match kind {
                "pageable" => model.k_panel_upload_at(2, size, avg((kind, size))),
                "stage" => model.k_panel_staging_at(
                    2,
                    size,
                    avg((kind, size)),
                    avg(("pinned", size)),
                    avg(("joint", size)),
                ),
                _ => {}
            }
        }
    }
    model
}

#[cfg(target_os = "linux")]
fn run_group(
    model: &std::sync::Arc<tensor_engine_runtime::CostModel>,
    [m, k, n]: [usize; 3],
    budget: usize,
    sessions: usize,
    trials: usize,
    data: [&[f32]; 2],
    expected: &[[i32; 7]],
) {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::{Device, DeviceSession};
    let barrier = std::sync::Barrier::new(sessions);
    let worker_call = |worker: usize| {
        let tid = std::fs::read_link("/proc/thread-self").unwrap();
        let tid = tid.file_name().unwrap().to_str().unwrap();
        let graph: tensor_engine_ir::Graph =
            "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
                .parse()
                .unwrap();
        let types = [vec![k], vec![k, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
        let g = graph.resolve(&types).unwrap();
        let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            rows: m,
            is_constant: i == 1,
            data: BufferView::from_slice(data[i]),
        });
        let mut result = vec![0f32; m * n];
        let owner = (sessions > 1).then(|| {
            cudarc::driver::CudaContext::new(0)
                .unwrap()
                .new_stream()
                .unwrap()
        });
        let mut gpu = if let Some(s) = &owner {
            // SAFETY: independent primary-context stream outlives this device.
            unsafe { tensor_engine_cuda::Device::with_external_stream(0, s.cu_stream()) }.unwrap()
        } else {
            tensor_engine_cuda::Device::new().unwrap()
        };
        assert!(gpu.has_cublas());
        let mut session = DeviceSession::new(&mut gpu);
        session.set_k_tiling(true);
        session.set_cost_model(Some(model.clone()));
        let pinned = |s: &DeviceSession<'_, tensor_engine_cuda::Device>| {
            s.device().k_pinned_capacity().iter().sum::<usize>()
        };
        for trial in 0..trials {
            result.fill(f32::NAN);
            let mut out = [TensorBatchOutput {
                descriptor: g.output_descriptors()[0].clone(),
                rows: m,
                data: MutableBufferView::from_slice(&mut result),
            }];
            let before = pinned(&session);
            barrier.wait();
            let start = std::time::Instant::now();
            session.execute(&g, &inputs, &[], &mut out, budget).unwrap();
            let ns = start.elapsed().as_nanos();
            let s = session.resources();
            let after = pinned(&session);
            barrier.wait();
            assert_eq!(s.uploaded_bytes, 4 * (m + n) * k);
            assert_eq!(s.downloaded_bytes, 4 * m * n);
            assert!(s.peak_bytes <= budget);
            for (i, &v) in result.iter().enumerate() {
                assert_eq!(v, expected[i / n][i % n % 7] as f32);
            }
            println!(
                "{m},{k},{n},{budget},{sessions},{worker},{tid},{trial},{},{},{ns},{},{},{},{before},{after},0",
                s.k_sessions,
                1 + s.k_pipelines,
                s.uploaded_bytes,
                s.downloaded_bytes,
                s.peak_bytes
            );
        }
    };
    if sessions == 1 {
        worker_call(0);
    } else {
        std::thread::scope(|scope| {
            let call = &worker_call;
            for worker in 0..sessions {
                scope.spawn(move || call(worker));
            }
        });
    }
}
