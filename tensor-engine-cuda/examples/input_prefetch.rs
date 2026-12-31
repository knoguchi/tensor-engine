//! Paired demand-upload and input-prefetch trials over a branching graph.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::DeviceSession;
    let mut gpu = tensor_engine_cuda::Device::new()?;
    assert!(gpu.has_cublas());
    let graph: tensor_engine_ir::Graph = "(graph (per_row x Float32) (shared w Float32)
    (per_row y Float32) (shared v Float32) (per_row z Float32) (shared u Float32)
    (let* ((a (matmul x w)) (b (matmul y v)) (c (matmul z u)))
    (output (add (add a b) c))))"
        .parse()?;
    println!("n,budget,mode,trial,ns,h2d,d2h,prefetch,evictions,spill,reload,peak");
    for n in [1024, 2048] {
        let types = std::array::from_fn::<_, 6, _>(|i| {
            TensorDescriptor::new(
                DType::Float32,
                if i % 2 == 0 { vec![n] } else { vec![n, n] },
            )
        });
        let g = graph.resolve(&types)?;
        let keys = std::array::from_fn::<_, 6, _>(|i| (i % 2 == 1).then_some([i as u8; 16]));

        let mut data = std::array::from_fn::<_, 6, _>(|slot| {
            (0..n * n)
                .map(|i| (((i * 17 + slot * 11) % 31) as f32 - 15.) / 256.)
                .collect::<Vec<_>>()
        });
        let mut results = [vec![0f32; n * n], vec![0f32; n * n]];
        for units in 3..=7 {
            let budget = units * n * n * 4;
            for trial in 0..24 {
                for i in [0, 2, 4] {
                    data[i][0] = trial as f32 / 32.;
                }
                let inputs = std::array::from_fn::<_, 6, _>(|i| TensorBatch {
                    descriptor: types[i].clone(),
                    rows: n,
                    is_constant: i % 2 == 1,
                    data: BufferView::from_slice(&data[i]),
                });
                for early in [trial % 2 == 1, trial % 2 == 0] {
                    let mut session = DeviceSession::new(&mut gpu);
                    session.set_branch_overlap(true);
                    if early {
                        session.set_input_prefetch_limit(4 * n * n * 4);
                    }
                    let dst = &mut results[usize::from(early)];
                    dst.fill(f32::NAN);
                    let mut outputs = [TensorBatchOutput {
                        descriptor: types[0].clone(),
                        rows: n,
                        data: MutableBufferView::from_slice(dst),
                    }];
                    let start = Instant::now();
                    session.execute(&g, &inputs, &keys, &mut outputs, budget)?;
                    let elapsed = start.elapsed().as_nanos();
                    let s = session.resources();
                    assert!(s.peak_bytes <= budget);
                    if trial >= 3 {
                        println!(
                            "{n},{budget},{},{},{elapsed},{},{},{},{},{},{},{}",
                            if early { "prefetch" } else { "demand" },
                            trial - 3,
                            s.uploaded_bytes,
                            s.downloaded_bytes,
                            s.prefetched_input_bytes,
                            s.evictions,
                            s.spill_bytes,
                            s.reload_bytes,
                            s.peak_bytes
                        );
                    }
                }
                assert!(
                    results[0] == results[1],
                    "different results at {budget} bytes trial {trial}"
                );
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
