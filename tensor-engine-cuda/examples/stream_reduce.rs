//! Compare whole and tiled reductions. Large runs need >19 GiB free host RAM.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        memory::{self, Space},
    };
    use tensor_engine_runtime::DeviceSession;
    let large = std::env::args().any(|a| a == "--large");
    let mut gpu = tensor_engine_cuda::Device::new()?;
    println!("op,m,n,budget,trial,stream,ns,tiles,h2d,d2h,gpu,host,error");
    for soft in [false, true] {
        let kind = if soft { "softmax" } else { "sum" };
        let graph: tensor_engine_ir::Graph = if soft {
            "(graph (per_row x Float32) (output (softmax x)))"
        } else {
            "(graph (per_row x Float32) (shared w Float32) (output (reduce_sum (matmul x w) 0)))"
        }
        .parse()?;
        for (m, n) in if large {
            vec![(262145usize, 16384usize)]
        } else {
            vec![(4097, 4096), (16385, 4096)]
        } {
            let len = m * n;
            let mut x = vec![0f32; if soft { len } else { m }];
            if soft {
                x[0] = 40.;
                x[len / 2] = 41.;
                x[len - 1] = 42.;
            } else {
                for (i, v) in x.iter_mut().enumerate() {
                    *v = (i % 4 + 1) as f32;
                }
            }
            let w = vec![1f32; n];
            let mut args = vec![TensorBatch {
                descriptor: TensorDescriptor::new(
                    DType::Float32,
                    if soft { vec![len] } else { vec![m, 1] },
                ),
                rows: 1,
                is_constant: false,
                data: BufferView::from_slice(&x),
            }];
            if !soft {
                args.push(TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float32, [1, n]),
                    rows: 1,
                    is_constant: true,
                    data: BufferView::from_slice(&w),
                });
            }
            let resolved = graph.resolve(
                &args
                    .iter()
                    .map(|a| a.descriptor.clone())
                    .collect::<Vec<_>>(),
            )?;
            let mut result = vec![0f32; if soft { len } else { n }];
            let sum = x.iter().take(m).map(|&v| v as f64).sum::<f64>();
            let z = 1. + (-1f64).exp() + (-2f64).exp() + (len - 3) as f64 * (-42f64).exp();
            for budget in if large {
                vec![256 << 20, 1024 << 20]
            } else {
                vec![16 << 20, 32 << 20]
            } {
                for trial in 0..if large { 1 } else { 4 } {
                    for stream in [trial % 2, 1 - trial % 2] {
                        if large && budget != 256 << 20 && stream == 0 {
                            continue;
                        }
                        result.fill(f32::NAN);
                        let mut session = DeviceSession::new(&mut gpu);
                        let mut out = [TensorBatchOutput {
                            descriptor: resolved.output_descriptors()[0].clone(),
                            rows: 1,
                            data: MutableBufferView::from_slice(&mut result),
                        }];
                        let keys = [None, Some([4; 16])];
                        memory::reset_peaks();
                        let begin = std::time::Instant::now();
                        let (tiles, up, down, peak) = if stream == 1 {
                            let s = session.execute_streaming(
                                &resolved,
                                &args,
                                &keys[..args.len()],
                                &mut out,
                                budget,
                            )?;
                            assert!(s.tile_extent.is_some());
                            (s.tiles, s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes)
                        } else {
                            session.execute(
                                &resolved,
                                &args,
                                &keys[..args.len()],
                                &mut out,
                                budget,
                            )?;
                            let s = session.resources();
                            (1, s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes)
                        };
                        let ns = begin.elapsed().as_nanos();
                        assert!(peak <= budget);
                        let err = if soft {
                            let mut mass = 0f64;
                            let mut err = 0f64;
                            let small = (-42f64).exp() / z;
                            for (i, &y) in result.iter().enumerate() {
                                assert!(y.is_finite());
                                let expected = if x[i] == 0. {
                                    small
                                } else {
                                    (x[i] as f64 - 42.).exp() / z
                                };
                                mass += y as f64;
                                err = err.max(((y as f64 - expected) / expected).abs());
                            }
                            assert!((mass - 1.).abs() < 1e-4, "{mass}");
                            err
                        } else {
                            result
                                .iter()
                                .map(|&y| {
                                    assert!(y.is_finite());
                                    (y as f64 - sum).abs()
                                })
                                .fold(0f64, f64::max)
                        };
                        println!(
                            "{kind},{m},{n},{budget},{trial},{stream},{ns},{tiles},{up},{down},{peak},{},{err}",
                            memory::peak(Space::Host)
                        );
                        assert!(err < 1e-4, "{err}");
                    }
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
