//! A GPU producer with simultaneous CPU and GPU consumers and a GPU join.
#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::Device;
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{DeviceSession, execute};
    let trace = std::env::args().any(|s| s == "--trace");
    let mut device = Device::new()?;
    println!("rows,width,depth,mode,trial,ns,peak,prefetched,max_error");
    for (rows, n) in [(32usize, 512usize), (128, 512), (256, 1024)] {
        for depth in [1, 8, 32] {
            let mut chain = "a".to_owned();
            for _ in 0..depth {
                chain = format!("(matmul {chain} v)");
            }
            let graph: Graph = format!(
                "(graph (per_row x Float32) (shared u Float32) (shared v Float32)
                (let* ((a (add x x)) (c (matmul a u)) (b {chain})) (output (add c b))))"
            )
            .parse()?;
            let types =
                [vec![n], vec![n, n], vec![n, n]].map(|s| TensorDescriptor::new(DType::Float32, s));
            let resolved = graph.resolve(&types)?;
            let mut vals = [rows * n, n * n, n * n].map(|len| {
                (0..len)
                    .map(|i| ((i * 31 % 251) as f32 - 125.) / 8192.)
                    .collect::<Vec<_>>()
            });
            // Normalized Walsh matrix keeps deep branches nonzero.
            let scale = 1.0 / (n as f32).sqrt();
            for (index, value) in vals[2].iter_mut().enumerate() {
                *value = if ((index / n) & (index % n)).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
            let inputs = std::array::from_fn::<_, 3, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows,
                is_constant: i != 0,
                data: BufferView::from_slice(&vals[i]),
            });
            let mut reference = vec![0f32; n * rows];
            execute(
                &resolved,
                &inputs,
                &mut [TensorBatchOutput {
                    descriptor: types[0].clone(),
                    rows,
                    data: MutableBufferView::from_slice(&mut reference),
                }],
            )?;
            let mut session = DeviceSession::new(&mut device);
            session.set_host_inputs([1]);
            session.set_branch_overlap(true);
            let mut result = reference.clone();
            for trial in 0..if trace { 3 } else { 15 } {
                for mode in [trial % 2, 1 - trial % 2] {
                    result.fill(f32::NAN);
                    let mut out = [TensorBatchOutput {
                        descriptor: types[0].clone(),
                        rows,
                        data: MutableBufferView::from_slice(&mut result),
                    }];
                    session.set_prefetch_limit(mode * rows * n * 4);
                    let start = Instant::now();
                    session.execute(
                        &resolved,
                        &inputs,
                        &[None, None, Some([1; 16])],
                        &mut out,
                        128 << 20,
                    )?;
                    let ns = start.elapsed().as_nanos();
                    let stats = session.resources();
                    assert_eq!(stats.prefetched_bytes, mode * rows * n * 4);
                    assert_eq!(stats.evictions, 0);
                    let mut error = 0f32;
                    for (x, y) in result.iter().zip(&reference) {
                        let delta = (x - y).abs();
                        assert!(delta <= 1e-5 * y.abs().max(1.));
                        error = error.max(delta);
                    }
                    println!(
                        "{rows},{n},{depth},{mode},{trial},{ns},{},{},{error}",
                        stats.peak_bytes, stats.prefetched_bytes
                    );
                }
            }
        }
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
