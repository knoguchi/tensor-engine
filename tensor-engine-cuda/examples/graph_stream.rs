//! Bounded graph execution with a wide intermediate and small host I/O.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
        memory::{self, Space},
    };
    use tensor_engine_runtime::DeviceSession;
    let large = std::env::args().any(|s| s == "--large");
    let old = std::env::args().any(|s| s == "--baseline");
    let mut gpu = tensor_engine_cuda::Device::new()?;
    println!("case,rows,m,n,budget,mode,trial,ns,tiles,h2d,d2h,device_peak,host_peak");
    for (kind, rows, m, n) in if large {
        vec![("wide", 1, 262145, 16384)]
    } else {
        vec![
            ("fork", 4097, 1, 4096),
            ("fork", 8193, 1, 8192),
            ("wide", 1, 16385, 4096),
        ]
    } {
        let fork = kind == "fork";
        let expr = if fork {
            "(graph (per_row x Float32) (shared w Float32) (let* ((a (matmul x w)) (b (add a a)) (c (mul a a))) (output (reduce_sum (add b c) 0) (reduce_sum a 0))))"
        } else {
            "(graph (per_row x Float32) (shared w Float32) (output (reduce_sum (matmul x w) 1)))"
        };
        let graph: tensor_engine_ir::Graph = expr.parse()?;
        let types = [if fork { vec![1] } else { vec![m, 1] }, vec![1, n]]
            .map(|s| TensorDescriptor::new(DType::Float32, s));
        let resolved = graph.resolve(&types)?;
        let x = (0..rows * m)
            .map(|i| (i % 4 + 1) as f32)
            .collect::<Vec<_>>();
        let w = vec![1f32; n];
        let args = [&x, &w].map(|v| BufferView::from_slice(v));
        let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
            descriptor: types[i].clone(),
            data: args[i],
            rows,
            is_constant: i == 1,
        });
        let mut data = vec![vec![0f32; rows * m]; resolved.output_descriptors().len()];
        for mb in if large {
            vec![256, 1024]
        } else {
            vec![32, 128]
        } {
            let budget = mb << 20;
            if large && old && mb != 256 {
                continue;
            }
            for trial in 0..if large && old { 1 } else { 4 } {
                for mode in [trial % 2, 1 - trial % 2] {
                    if large && (mode == 0) != old {
                        continue;
                    }
                    let mut session = DeviceSession::new(&mut gpu);
                    for v in &mut data {
                        v.fill(f32::NAN);
                    }
                    let mut out = data
                        .iter_mut()
                        .zip(resolved.output_descriptors())
                        .map(|(v, d)| TensorBatchOutput {
                            descriptor: d.clone(),
                            rows,
                            data: MutableBufferView::from_slice(v),
                        })
                        .collect::<Vec<_>>();
                    let keys = [None, Some([1; 16])];
                    memory::reset_peaks();
                    let begin = std::time::Instant::now();
                    let (tiles, up, down, peak) = if mode == 0 {
                        session.execute(&resolved, &inputs, &keys, &mut out, budget)?;
                        let s = session.resources();
                        (1, s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes)
                    } else {
                        let s = session
                            .execute_streaming(&resolved, &inputs, &keys, &mut out, budget)?;
                        (s.tiles, s.uploaded_bytes, s.downloaded_bytes, s.peak_bytes)
                    };
                    let ns = begin.elapsed().as_nanos();
                    assert!(peak <= budget);
                    for (j, v) in data.iter().enumerate() {
                        for (&a, &y) in x.iter().zip(v) {
                            assert_eq!(
                                y,
                                if fork && j == 0 {
                                    (2. * a + a * a) * n as f32
                                } else {
                                    a * n as f32
                                }
                            );
                        }
                    }
                    println!(
                        "{kind},{rows},{m},{n},{budget},{mode},{trial},{ns},{tiles},{up},{down},{peak},{}",
                        memory::peak(Space::Host)
                    );
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
