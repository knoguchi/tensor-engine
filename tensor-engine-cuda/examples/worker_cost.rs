//! Calibrate CPU row blocks in the same scoped worker as the shared product.
#[cfg(target_os = "linux")]
fn main() {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_runtime::execute;
    if std::env::args().any(|a| a == "--launch") {
        let mut times = Vec::new();
        for _ in 0..101 {
            let start = Instant::now();
            std::thread::scope(|s| s.spawn(|| std::hint::black_box(1)).join().unwrap());
            times.push(start.elapsed().as_nanos());
        }
        times.sort_unstable();
        println!("{}", times[50]);
        return;
    }
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
            .parse()
            .unwrap();
    println!("m,k,n,trial,ns");
    for (k, n) in [(1024, 1024), (2048, 1024)] {
        let types = [vec![k], vec![k, n]].map(|shape| TensorDescriptor::new(DType::Float32, shape));
        let resolved = graph.resolve(&types).unwrap();
        let w = vec![0.25f32; k * n];
        for m in [8, 16, 32, 64, 128, 256, 512, 1024] {
            let x = vec![0.5f32; m * k];
            let mut out = vec![0f32; m * n];
            for trial in 0..19 {
                let start = Instant::now();
                std::thread::scope(|s| {
                    s.spawn(|| {
                        let args = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                            descriptor: types[i].clone(),
                            rows: m,
                            is_constant: i == 1,
                            data: BufferView::from_slice(if i == 0 { &x } else { &w }),
                        });
                        execute(
                            &resolved,
                            &args,
                            &mut [TensorBatchOutput {
                                descriptor: resolved.output_descriptors()[0].clone(),
                                rows: m,
                                data: MutableBufferView::from_slice(&mut out),
                            }],
                        )
                        .unwrap()
                    })
                    .join()
                    .unwrap()
                });
                let ns = start.elapsed().as_nanos();
                assert!(out.iter().all(|&y| y == k as f32 / 8.));
                if trial >= 2 {
                    println!("{m},{k},{n},{trial},{ns}");
                }
            }
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn main() {}
