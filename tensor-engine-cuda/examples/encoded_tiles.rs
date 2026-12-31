//! Host-to-host comparison of the original fallback and streamed 8-bit products.
//! Copy this example into #152 and run with --baseline for the reference.
//! --large materializes one >16 GiB weight at a time. Allow 21 GiB free RAM.
#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, Encoding, MutableBufferView, TensorBatch, TensorBatchOutput,
        TensorDescriptor,
        memory::{self, Space},
    };
    use tensor_engine_runtime::DeviceSession;
    let eight = std::env::args().any(|a| a == "--large-eight");
    let large = eight || std::env::args().any(|a| a == "--large");
    let baseline = std::env::args().any(|a| a == "--baseline");
    let mode = if baseline { "baseline" } else { "stream" };
    let mut device = tensor_engine_cuda::Device::new()?;
    let shapes: &[(usize, usize, usize)] = if eight {
        &[(8, 32768, 532480)]
    } else if large {
        &[(4, 32768, 532480)]
    } else {
        &[(1, 8192, 1024), (16, 4096, 4096), (128, 8192, 2048)]
    };
    println!(
        "mode,format,m,k,n,weight_bytes,budget,trial,ns,h2d,d2h,peak_device,peak_host_scratch,max_abs"
    );
    for (format, dtype, encoding) in [
        ("Q8_0", DType::Float32, Encoding::Q8_0),
        ("Int8", DType::Int8, Encoding::Plain),
    ] {
        let graph: tensor_engine_ir::Graph =
            format!("(graph (per_row x Float32) (shared w {format}) (output (matmul x w)))")
                .parse()?;
        for &(m, k, n) in shapes {
            let types = [
                TensorDescriptor::new(DType::Float32, [k]),
                TensorDescriptor::encoded(dtype, encoding, [k, n]),
            ];
            let g = graph.resolve(&types)?;
            // Each group reaches 127, making activation quantization exact.
            // Seven distinct columns give a cheap independent reference.
            let x: Vec<f32> = (0..m * k)
                .map(|i| {
                    if i % 32 == 0 {
                        127.
                    } else {
                        (i % 13) as f32 - 6.
                    }
                })
                .collect();
            let value = |p: usize, j: usize| ((p * 5 + j) % 7) as i8 - 3;
            let mut expected = vec![[0i32; 7]; m];
            for (row, ys) in expected.iter_mut().enumerate() {
                for p in 0..k {
                    for (j, y) in ys.iter_mut().enumerate() {
                        *y += x[row * k + p] as i32 * i32::from(value(p, j));
                    }
                }
            }
            let weight_bytes = types[1].byte_size(1)?;
            let mut weights = vec![0i8; weight_bytes];
            if encoding == Encoding::Q8_0 {
                let columns: Vec<_> = (0..7)
                    .map(|j| {
                        let mut col = Vec::with_capacity(k / 32 * 34);
                        for p in (0..k).step_by(32) {
                            col.extend([0, 0x3c]);
                            col.extend((p..p + 32).map(|i| value(i, j)));
                        }
                        col
                    })
                    .collect();
                for (j, col) in weights.chunks_exact_mut(k / 32 * 34).enumerate() {
                    col.copy_from_slice(&columns[j % 7]);
                }
            } else {
                let rows: Vec<_> = (0..7)
                    .map(|p| (0..n).map(|j| value(p, j)).collect::<Vec<_>>())
                    .collect();
                for (p, row) in weights.chunks_exact_mut(n).enumerate() {
                    row.copy_from_slice(&rows[p % 7]);
                }
            }
            let views = [BufferView::from_slice(&x), BufferView::from_slice(&weights)];
            let args = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows: m,
                is_constant: i == 1,
                data: views[i],
            });
            let mut result = vec![f32::NAN; m * n];
            for &mib in if large {
                &[256, 1024][..]
            } else {
                &[1, 4, 32][..]
            } {
                let budget = mib << 20;
                let mut session = DeviceSession::new(&mut device);
                session.set_k_tiling(true);
                session.set_matmul_tiling(true);
                for trial in 0..=if large { 3 } else { 7 } {
                    result.fill(f32::NAN);
                    let mut out = [TensorBatchOutput {
                        descriptor: g.output_descriptors()[0].clone(),
                        rows: m,
                        data: MutableBufferView::from_slice(&mut result),
                    }];
                    memory::reset_peaks();
                    let start = std::time::Instant::now();
                    session.execute(&g, &args, &[], &mut out, budget)?;
                    let ns = start.elapsed().as_nanos();
                    let s = session.resources();
                    let host = memory::peak(Space::Host);
                    assert!(s.peak_bytes <= budget);
                    let mut max_abs = 0f32;
                    for (i, &v) in result.iter().enumerate() {
                        let error = (v - expected[i / n][i % n % 7] as f32).abs();
                        assert_eq!(error, 0., "{format} at {i}");
                        max_abs = max_abs.max(error);
                    }
                    if !baseline || budget > weight_bytes {
                        assert!(s.uploaded_bytes >= weight_bytes + 4 * m * k);
                        assert_eq!(s.downloaded_bytes, 4 * m * n);
                    } else {
                        assert_eq!(
                            (s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes),
                            (0, 0, 0)
                        );
                    }
                    if trial > 0 {
                        println!(
                            "{mode},{format},{m},{k},{n},{weight_bytes},{budget},{trial},{ns},{},{},{},{host},{max_abs}",
                            s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
