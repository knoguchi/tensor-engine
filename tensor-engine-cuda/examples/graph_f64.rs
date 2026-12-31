//! Compare host-to-host CPU, eager CUDA and captured CUDA graph execution.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("requires Linux CUDA");
}

#[cfg(target_os = "linux")]
fn main() {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::{Device, GraphBatch, GraphPipeline};
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{DeviceSession, execute};

    let mut gpu = Device::new().unwrap();
    let budget = 1 << 29;
    println!(
        "case,rows,width,trial,cpu_us,cuda_us,replay_us,cuda_max_abs,replay_max_abs,cuda_steps"
    );
    for (name, body) in [
        ("map", "(exp (mul (add x 0.0000000000001) x))"),
        ("sum", "(reduce_sum x 0)"),
        ("softmax", "(softmax x)"),
        ("matmul", "(matmul x w)"),
        ("pipeline", "(softmax (add (matmul x w) 0.012345678912345))"),
    ] {
        let matrix = body.contains("matmul");
        let shared = if matrix { "(shared w Float64)" } else { "" };
        let g: Graph = format!("(graph (per_row x Float64) {shared} (output {body}))")
            .parse()
            .unwrap();
        for (rows, k) in [(1, 128), (64, 256), (512, 512)] {
            let data = |n: usize| {
                (0..n)
                    .map(|i| ((i * 7919 + 13) % 1009) as f64 / 1009. - 0.5)
                    .collect::<Vec<_>>()
            };
            let x = data(rows * k);
            let w = data(k * k);
            let mut inputs = vec![TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float64, [k]),
                rows,
                is_constant: false,
                data: BufferView::from_slice(&x),
            }];
            let mut shared = Vec::new();
            if matrix {
                inputs.push(TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float64, [k, k]),
                    rows,
                    is_constant: true,
                    data: BufferView::from_slice(&w),
                });
                shared.push(&w[..]);
            }
            let graph = g
                .resolve(
                    &inputs
                        .iter()
                        .map(|b| b.descriptor.clone())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let desc = graph.output_descriptors()[0].clone();
            let mut expected = vec![0f64; desc.byte_size(rows).unwrap() / 8];
            let mut actual = expected.clone();
            let mut session = DeviceSession::new(&mut gpu);
            let mut times = Vec::new();
            let mut steps = 0;
            let compare = |a: &[f64], b: &[f64]| {
                assert_eq!(a.len(), b.len());
                let mut max = 0f64;
                for (&x, &y) in a.iter().zip(b) {
                    let d = (x - y).abs();
                    assert!(d <= 1e-12 * (1. + x.abs()), "{name} {rows} {k}: {x} vs {y}");
                    max = max.max(d);
                }
                max
            };
            for trial in 0..=7 {
                let mut cpu = [TensorBatchOutput {
                    descriptor: desc.clone(),
                    data: MutableBufferView::from_slice(&mut expected),
                    rows,
                }];
                let mut cuda = [TensorBatchOutput {
                    descriptor: desc.clone(),
                    data: MutableBufferView::from_slice(&mut actual),
                    rows,
                }];
                let start = Instant::now();
                execute(&graph, &inputs, &mut cpu).unwrap();
                let cpu_us = start.elapsed().as_secs_f64() * 1e6;
                session.set_profiling(trial == 0);
                let start = Instant::now();
                session
                    .execute(&graph, &inputs, &[], &mut cuda, budget)
                    .unwrap();
                let cuda_us = start.elapsed().as_secs_f64() * 1e6;
                if trial == 0 {
                    steps = session.profile().len();
                    assert!(
                        steps > 0 && session.profile().iter().all(|p| p.on_device),
                        "{:?}",
                        session.profile()
                    );
                }
                times.push((cpu_us, cuda_us, compare(&expected, &actual)));
            }
            drop(session);
            let mut pipeline =
                GraphPipeline::new_f64(&mut gpu, &graph, &shared, &[rows], budget).unwrap();
            let batches = [GraphBatch {
                rows,
                inputs: &[&x],
            }];
            let mut results = Vec::new();
            for (trial, (cpu, cuda, diff)) in times.into_iter().enumerate() {
                let start = Instant::now();
                pipeline.run_into(&batches, &mut results).unwrap();
                let replay = start.elapsed().as_secs_f64() * 1e6;
                let delta = compare(&expected, &results[0][0]);
                if trial > 0 {
                    println!(
                        "{name},{rows},{k},{trial},{cpu:.3},{cuda:.3},{replay:.3},{diff:e},{delta:e},{steps}"
                    );
                }
            }
        }
    }
}
