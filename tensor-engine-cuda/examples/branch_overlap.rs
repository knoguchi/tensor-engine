//! Compare graph order with device-first scheduling at identical placements.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{DeviceSession, execute};

    let trace = std::env::args().nth(1).as_deref() == Some("--trace");
    let mut device = Device::new()?;
    println!("graph,rows,cpu_k,gpu_k,n,overlap,trial,elapsed_ns,peak_bytes,max_error");
    for (kind, outputs) in [("fork", "a b"), ("join", "(add a b)")] {
        let graph: Graph = format!(
            "(graph (per_row x Float32) (shared u Float32)
            (per_row y Float32) (shared v Float32)
            (let* ((a (matmul x u)) (b (matmul y v))) (output {outputs})))"
        )
        .parse()?;
        for (cpu_k, gpu_k, n) in [(32, 1024, 256), (64, 4096, 1024)] {
            let types = [vec![cpu_k], vec![cpu_k, n], vec![gpu_k], vec![gpu_k, n]]
                .map(|s| TensorDescriptor::new(DType::Float32, s));
            let resolved = graph.resolve(&types)?;
            for rows in [8, 64, 256] {
                let values = [rows * cpu_k, cpu_k * n, rows * gpu_k, gpu_k * n].map(|len| {
                    (0..len)
                        .map(|i| ((i * 31 % 251) as f32 - 125.) / 1024.)
                        .collect::<Vec<_>>()
                });
                let inputs = std::array::from_fn::<_, 4, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows,
                    is_constant: i % 2 == 1,
                    data: BufferView::from_slice(&values[i]),
                });
                let mut result = vec![vec![0.; n * rows]; resolved.output_descriptors().len()];
                let mut session = DeviceSession::new(&mut device);
                session.set_host_inputs([1]);
                let keys = [None, None, None, Some([1; 16])];
                let mut reference = result.clone();
                let mut expected: Vec<_> = resolved
                    .output_descriptors()
                    .iter()
                    .zip(&mut reference)
                    .map(|(descriptor, r)| TensorBatchOutput {
                        descriptor: descriptor.clone(),
                        rows,
                        data: MutableBufferView::from_slice(r),
                    })
                    .collect();
                execute(&resolved, &inputs, &mut expected)?;
                let mut peak = None;
                for trial in 0..if trace { 2 } else { 25 } {
                    for mode in [trial % 2, 1 - trial % 2] {
                        for r in &mut result {
                            r.fill(f32::NAN);
                        }
                        let mut out: Vec<_> = resolved
                            .output_descriptors()
                            .iter()
                            .zip(&mut result)
                            .map(|(descriptor, r)| TensorBatchOutput {
                                descriptor: descriptor.clone(),
                                rows,
                                data: MutableBufferView::from_slice(r),
                            })
                            .collect();
                        session.set_branch_overlap(mode == 1);
                        let start = Instant::now();
                        session.execute(&resolved, &inputs, &keys, &mut out, 128 << 20)?;
                        let ns = start.elapsed().as_nanos();
                        let stats = session.resources();
                        assert_eq!(stats.evictions, 0);
                        assert_eq!(*peak.get_or_insert(stats.peak_bytes), stats.peak_bytes);
                        let mut error = 0f32;
                        for (a, b) in result.iter().flatten().zip(reference.iter().flatten()) {
                            let delta = (a - b).abs();
                            assert!(delta <= 1e-5 * b.abs().max(1.));
                            error = error.max(delta);
                        }
                        if trace || trial >= 4 {
                            println!(
                                "{kind},{rows},{cpu_k},{gpu_k},{n},{mode},{trial},{ns},{},{error}",
                                stats.peak_bytes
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
