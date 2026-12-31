//! Compare M/N tiling with streamed K panels. --large needs > 16 GiB free RAM.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::DeviceSession;
    let large = std::env::args().any(|a| a == "--large");
    let pipeline = std::env::args().any(|a| a == "--pipeline");
    let trace = std::env::args().any(|a| a == "--trace");
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))".parse()?;
    let shapes: &[(usize, usize, usize)] = if large {
        &[(4, 65537, 65536)]
    } else {
        &[(1, 65537, 257), (8, 8193, 1024), (128, 4097, 2048)]
    };
    println!("m,k,n,budget,trial,mode,ns,h2d,d2h,peak,error");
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
            for trial in 0..if trace {
                1
            } else if large {
                2
            } else {
                7
            } {
                for mode in [trial % 2, 1 - trial % 2] {
                    if (pipeline || trace) && mode == 0 {
                        continue;
                    }
                    session.set_k_pipeline(pipeline);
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
                        if pipeline { 2 } else { mode },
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
