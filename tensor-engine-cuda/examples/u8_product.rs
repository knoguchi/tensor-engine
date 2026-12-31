//! Paired, alternating runs of the same CUDA graph with resident weights.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("requires Linux and CUDA");
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::{Cones, Device, EpilogueMode, Expressions};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::DeviceSession;
    let graph: Graph =
        "(graph (per_row x UInt8) (shared w Float32) (output (matmul (convert x Float32) w)))"
            .parse()?;
    let cones = Cones::new(&graph);
    let mut device = Device::new()?;
    println!("rows,k,n,pair,mode,ns,h2d_bytes,d2h_bytes,peak_bytes,max_abs,max_scaled,unequal");
    for (k, n) in [(64, 64), (127, 259), (512, 128), (128, 512), (1024, 1024)] {
        let w: Vec<_> = (0..k * n)
            .map(|i| ((i * 137 % 997) as f32 - 498.) / 997.)
            .collect();
        for rows in [1, 8, 64, 512, 2048] {
            let x: Vec<_> = (0..rows * k).map(|i| (i * 73 + i / 13) as u8).collect();
            let types = [
                TensorDescriptor::new(DType::UInt8, [k]),
                TensorDescriptor::new(DType::Float32, [k, n]),
            ];
            let g = graph.resolve(&types)?;
            let inputs = [
                TensorBatch {
                    descriptor: types[0].clone(),
                    is_constant: false,
                    rows,
                    data: BufferView::from_slice(&x),
                },
                TensorBatch {
                    descriptor: types[1].clone(),
                    is_constant: true,
                    rows,
                    data: BufferView::from_slice(&w),
                },
            ];
            let mut reference = vec![0f32; rows * n];
            let mut result = reference.clone();
            for block in 0..10 {
                for order in 0..2 {
                    let fused = (block + order) % 2 == 1;
                    let mut s = DeviceSession::new(&mut device);
                    let policy = if fused {
                        EpilogueMode::Fused
                    } else {
                        EpilogueMode::Separate
                    };
                    s.set_fusion(Expressions::new(&cones).with_epilogues(policy));
                    let keys = [None, Some([1; 16])];
                    let mode = if fused { "fused" } else { "explicit" };
                    let mut run = |s: &mut DeviceSession<'_, Device>| {
                        let mut out = [TensorBatchOutput {
                            descriptor: g.output_descriptors()[0].clone(),
                            rows,
                            data: MutableBufferView::from_slice(&mut result),
                        }];
                        let start = Instant::now();
                        s.execute(&g, &inputs, &keys, &mut out, 256 << 20)?;
                        Ok::<_, tensor_engine_core::TensorError>(start.elapsed().as_nanos())
                    };
                    s.set_profiling(true);
                    run(&mut s)?;
                    assert!(s.profile().iter().all(|p| p.on_device));
                    assert_eq!(s.profile().len(), if fused { 1 } else { 2 });
                    assert_eq!(
                        s.profile().last().unwrap().fused,
                        fused.then_some("UInt8MatMul")
                    );
                    s.set_profiling(false);
                    run(&mut s)?;
                    let mut times = Vec::with_capacity(5);
                    for _ in 0..5 {
                        let t = run(&mut s)?;
                        let r = s.resources();
                        assert_eq!(r.matched_weight_bytes, k * n * 4);
                        times.push((t, r));
                    }
                    if block == 0 && !fused {
                        reference.copy_from_slice(&result);
                    }
                    let mut abs = 0f32;
                    let mut scaled = 0f32;
                    let mut unequal = 0;
                    for (&a, &b) in reference.iter().zip(&result) {
                        let d = (a - b).abs();
                        assert!(
                            d.is_finite() && d <= 0.05 + 1e-5 * a.abs(),
                            "{rows} {k} {n}: {a} {b}"
                        );
                        abs = abs.max(d);
                        scaled = scaled.max(d / a.abs().max(1.));
                        unequal += usize::from(a != b);
                    }
                    for (i, (t, r)) in times.iter().enumerate() {
                        println!(
                            "{rows},{k},{n},{},{mode},{t},{},{},{},{abs},{scaled},{unequal}",
                            block * 5 + i,
                            r.uploaded_bytes,
                            r.downloaded_bytes,
                            r.peak_bytes
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
