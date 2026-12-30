use std::{hint::black_box, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    TensorError,
};
use tensor_engine_cpu::{matmul, ops};
use tensor_engine_cuda::Device as Cuda;
use tensor_engine_ir::{BinaryOp, Cardinality, GraphBuilder, ShapeConstraint, TensorType, UnaryOp};
use tensor_engine_runtime::{Device, DeviceOp, Operand};

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + i / 13 + seed) % 127) as f32 - 63.) / 128.)
        .collect()
}

fn case(
    gpu: &mut Cuda,
    name: &str,
    rows: usize,
    k: usize,
    n: usize,
    samples: usize,
) -> Result<(), TensorError> {
    let mut b = GraphBuilder::new();
    let ty = || TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    };
    let x = b.input(ty(), Cardinality::PerRow);
    let mut descriptors = vec![TensorDescriptor::new(DType::Float32, [k])];
    let mut data_in = vec![data(rows * k, 1)];
    let shared = name == "matmul";
    let id = match name {
        "exp" => b.unary(UnaryOp::Exp, x)?,
        "softmax" => b.softmax(x)?,
        "sum" => b.reduce_sum(x, 0)?,
        "matmul" => {
            let w = b.input(ty(), Cardinality::Shared);
            descriptors.push(TensorDescriptor::new(DType::Float32, [k, n]));
            data_in.push(data(k * n, 17));
            b.matmul(x, w)?
        }
        "add" | "mul" => {
            let y = b.input(ty(), Cardinality::PerRow);
            descriptors.push(descriptors[0].clone());
            data_in.push(data(rows * k, 17));
            b.binary(
                if name == "add" {
                    BinaryOp::Add
                } else {
                    BinaryOp::Mul
                },
                x,
                y,
            )?
        }
        _ => unreachable!(),
    };
    let ir = b.finish([id])?;
    let graph = ir.resolve(&descriptors)?;
    let output = &graph.output_descriptors()[0];
    assert_eq!(output.byte_size(rows)?, rows * n * 4);
    let inputs: Vec<_> = descriptors
        .iter()
        .zip(&data_in)
        .enumerate()
        .map(|(i, (d, v))| TensorBatch {
            descriptor: d.clone(),
            rows,
            data: BufferView::from_slice(v),
            is_constant: shared && i == 1,
        })
        .collect();
    let operands: Vec<_> = inputs
        .iter()
        .map(|t| Operand {
            descriptor: &t.descriptor,
            offset: 0,
            is_constant: t.is_constant,
            is_converted: false,
        })
        .collect();
    let op = DeviceOp {
        id,
        node: graph.node(id),
        operands: &operands,
        output,
        rows,
    };
    assert_eq!(gpu.workspace(&op), Some(0));
    let mut reference = vec![0f32; rows * n];
    let mut actual = vec![0f32; rows * n];
    let mut times = Vec::new();
    let cached = if shared {
        Some(Device::upload(gpu, inputs[1].data)?)
    } else {
        None
    };
    for i in 0..samples + 3 {
        let mut out = TensorBatchOutput {
            descriptor: output.clone(),
            rows,
            data: MutableBufferView::from_slice(&mut reference),
        };
        // Amortize timer overhead on sub-microsecond CPU cases.
        let loops = if rows * k <= 1024 && !shared { 64 } else { 1 };
        let t = Instant::now();
        for _ in 0..loops {
            let a = black_box(&inputs[0]);
            match name {
                "add" => ops::add(a, &inputs[1], &mut out),
                "mul" => ops::mul(a, &inputs[1], &mut out),
                "exp" => ops::exp(a, &mut out),
                "sum" => ops::reduce_sum(a, 0, &mut out),
                "softmax" => ops::softmax(a, &mut out),
                "matmul" => matmul(a, &inputs[1], &mut out),
                _ => unreachable!(),
            }?;
            black_box(&out);
        }
        let cpu = t.elapsed().as_nanos() / loops;
        let mut view = MutableBufferView::from_slice(&mut actual);
        let dst = view.zeroed_bytes()?;
        // Drain deferred frees from the previous sample before timing an idle fence.
        gpu.finish()?;
        let t = Instant::now();
        gpu.finish()?;
        let idle = t.elapsed().as_nanos();
        let mut buffers = Vec::with_capacity(inputs.len());
        let mut uploads = [0; 2];
        let start = Instant::now();
        for (j, input) in inputs.iter().enumerate() {
            let t = Instant::now();
            buffers.push(Device::upload(gpu, input.data)?);
            uploads[j] = t.elapsed().as_nanos();
        }
        let refs: Vec<_> = buffers.iter().collect();
        let t = Instant::now();
        let result = gpu.enqueue(&op, &refs)?;
        let submitted = Instant::now();
        gpu.finish()?;
        let finished = Instant::now();
        gpu.download(&result, dst)?;
        let end = Instant::now();
        let mut error = 0f32;
        for (&a, &b) in reference.iter().zip(&actual) {
            assert!(
                (a - b).abs() <= 1e-4 * (1. + a.abs()),
                "{name} {rows} {k} {n}: {a} vs {b}"
            );
            error = error.max((a - b).abs());
        }
        // Second, independent host-to-host path for persistent weights.
        let cached_ns = if let Some(w) = &cached {
            let mut view = MutableBufferView::from_slice(&mut actual);
            let dst = view.zeroed_bytes()?;
            let t = Instant::now();
            let fresh = Device::upload(gpu, inputs[0].data)?;
            let y = gpu.compute(&op, &[&fresh, w])?;
            gpu.download(&y, dst)?;
            let elapsed = t.elapsed().as_nanos();
            for (&a, &b) in reference.iter().zip(&actual) {
                assert!((a - b).abs() <= 1e-4 * (1. + a.abs()));
                error = error.max((a - b).abs());
            }
            elapsed
        } else {
            0
        };
        if i >= 3 {
            times.push((
                cpu,
                idle,
                uploads,
                (submitted - t).as_nanos(),
                (finished - submitted).as_nanos(),
                (end - finished).as_nanos(),
                (end - start).as_nanos(),
                cached_ns,
                error,
            ));
        }
    }
    let kernel = gpu.last_kernel().unwrap_or(name);
    let rhs = data_in.get(1).map_or(0, |v| 4 * v.len());
    for (i, (cpu, idle, [x, y], submit, wait, down, total, cached_ns, error)) in
        times.into_iter().enumerate()
    {
        println!(
            "{name},{rows},{k},{n},{kernel},{},{rhs},{},{i},{cpu},{idle},{x},{y},{submit},{wait},{down},{total},{cached_ns},{error}",
            rows * k * 4,
            rows * n * 4
        );
    }
    Ok(())
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let samples = std::env::args()
        .nth(1)
        .map_or(Ok(21), |s| s.parse::<usize>())?;
    assert!(samples > 0);
    let mut gpu = Cuda::new()?;
    println!(
        "op,rows,k,n,kernel,x_bytes,rhs_bytes,out_bytes,sample,cpu_ns,idle_sync_ns,x_upload_ns,rhs_upload_ns,submit_ns,finish_ns,download_ns,total_ns,cached_weight_ns,max_abs_error"
    );
    for rows in [1, 8, 64, 256, 1024, 4096] {
        for k in [64, 512, 2048] {
            for op in ["add", "mul", "exp", "sum", "softmax"] {
                case(
                    &mut gpu,
                    op,
                    rows,
                    k,
                    if op == "sum" { 1 } else { k },
                    samples,
                )?;
            }
        }
        for (k, n) in [(64, 64), (512, 512), (512, 2048), (2048, 512)] {
            case(&mut gpu, "matmul", rows, k, n, samples)?;
        }
    }
    Ok(())
}
