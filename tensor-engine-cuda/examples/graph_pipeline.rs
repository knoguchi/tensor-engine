//! Compare ordinary DeviceSession execution with planned CUDA graph replay.
#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn main() -> Result<(), tensor_engine_core::TensorError> {
    use std::time::Instant;
    use tensor_engine_core::{
        BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    };
    use tensor_engine_cuda::{Device, GraphBatch, GraphPipeline};
    use tensor_engine_ir::{
        BinaryOp, Cardinality, GraphBuilder, ShapeConstraint, TensorType, UnaryOp,
    };
    use tensor_engine_runtime::DeviceSession;
    let args: Vec<_> = std::env::args().collect();
    let reuse = args.iter().any(|s| s == "--reuse");
    let budget = args[2].parse::<usize>().unwrap();
    let rows = [128, 512, 1024, 2048, 4096];
    let visits: &[usize] = if args.iter().any(|s| s == "--skew") {
        &[128, 512, 1024, 512, 2048, 512, 4096, 512]
    } else {
        &rows
    };
    let mut b = GraphBuilder::new();
    let ty = || TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    };
    let x = b.input(ty(), Cardinality::PerRow);
    let w = b.input(ty(), Cardinality::Shared);
    let bias = b.input(ty(), Cardinality::Shared);
    let dot = b.matmul(x, w)?;
    let shift = b.binary(BinaryOp::Add, dot, bias)?;
    let sq = b.binary(BinaryOp::Mul, shift, shift)?;
    let one = b.scalar(DType::Float32, 1.)?;
    let positive = b.binary(BinaryOp::Add, sq, one)?;
    let y = b.unary(UnaryOp::Sqrt, positive)?;
    let g = b.finish([y])?;
    let width = 512;
    let d = TensorDescriptor::new(DType::Float32, [width]);
    let matrix = TensorDescriptor::new(DType::Float32, [width, width]);
    let graph = g.resolve(&[d.clone(), matrix.clone(), d.clone()])?;
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|j| (((j * 37 + seed * 13) % 103) as f32 - 51.) / 128.)
            .collect::<Vec<_>>()
    };
    let weights = values(width * width, 31);
    let offsets = values(width, 18);
    let samples: Vec<_> = (0..6)
        .map(|i| {
            visits
                .iter()
                .enumerate()
                .map(|(j, &r)| values(r * width, i * visits.len() + j))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut gpu = Device::new()?;
    println!("mode,iteration,elapsed_ns,init_ns,graphs,planned_bytes,pinned_bytes");
    let mut references = Vec::new();
    if args[1] == "session" || args[1] == "check" {
        let start = Instant::now();
        let mut session = DeviceSession::new(&mut gpu);
        let setup = start.elapsed().as_nanos();
        let mut results: Vec<Vec<f32>> = Vec::new();
        for (i, cycle) in samples.iter().enumerate() {
            if !reuse {
                results.clear();
            }
            let start = Instant::now();
            results.resize_with(visits.len(), Vec::new);
            for (out, (&r, src)) in results.iter_mut().zip(visits.iter().zip(cycle)) {
                let inputs = [
                    TensorBatch {
                        descriptor: d.clone(),
                        rows: r,
                        data: BufferView::from_slice(src),
                        is_constant: false,
                    },
                    TensorBatch {
                        descriptor: matrix.clone(),
                        rows: r,
                        data: BufferView::from_slice(&weights),
                        is_constant: true,
                    },
                    TensorBatch {
                        descriptor: d.clone(),
                        rows: r,
                        data: BufferView::from_slice(&offsets),
                        is_constant: true,
                    },
                ];
                out.resize(r * width, 0.);
                session.execute(
                    &graph,
                    &inputs,
                    &[None, Some([1; 16]), Some([2; 16])],
                    &mut [TensorBatchOutput {
                        descriptor: d.clone(),
                        rows: r,
                        data: MutableBufferView::from_slice(out),
                    }],
                    budget,
                )?;
            }
            println!("session,{i},{},{setup},0,0,0", start.elapsed().as_nanos());
            if args[1] == "check" {
                references.extend(results.iter().cloned());
            }
        }
        if args[1] == "session" {
            return Ok(());
        }
    }
    assert!(args[1] == "pipeline" || args[1] == "check");
    let start = Instant::now();
    let mut pipe = GraphPipeline::new(&mut gpu, &graph, &[&weights, &offsets], &rows, budget)?;
    let setup = start.elapsed().as_nanos();
    assert!(pipe.bytes() <= budget);
    let mut results = Vec::new();
    for (i, cycle) in samples.iter().enumerate() {
        let inputs: Vec<_> = cycle.iter().map(|v| [v.as_slice()]).collect();
        let batches: Vec<_> = visits
            .iter()
            .zip(&inputs)
            .map(|(&rows, x)| GraphBatch { rows, inputs: x })
            .collect();
        if !reuse {
            results.clear();
        }
        let start = Instant::now();
        pipe.run_into(&batches, &mut results)?;
        println!(
            "pipeline,{i},{},{setup},{},{},{}",
            start.elapsed().as_nanos(),
            pipe.graph_count(),
            pipe.bytes(),
            pipe.pinned_bytes()
        );
        assert_eq!(results.len(), visits.len());
        for (j, result) in results.iter().enumerate() {
            assert_eq!(result[0].len(), visits[j] * width);
            assert!(result[0].iter().all(|x| x.is_finite()));
            if args[1] == "check" {
                let reference = &references[i * visits.len() + j];
                let mut max = 0f32;
                for (a, b) in reference.iter().zip(&result[0]) {
                    assert!((a - b).abs() <= 1e-5 * (1. + a.abs()), "{a} vs {b}");
                    max = max.max((a - b).abs());
                }
                eprintln!("checked {},{i},{j},{max}", visits[j]);
            }
        }
    }
    Ok(())
}
