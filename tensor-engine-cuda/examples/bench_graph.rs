//! Times one graph on the CPU runtime and on the device executor. Untracked.

use std::time::Instant;

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::CachedDevice;
use tensor_engine_ir::{BinaryOp, Cardinality, GraphBuilder, ShapeConstraint, TensorType, UnaryOp};

fn declared(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

fn main() {
    let hidden: usize = std::env::args().nth(1).map_or(256, |s| s.parse().unwrap());
    let rows: usize = std::env::args().nth(2).map_or(1, |s| s.parse().unwrap());
    let layers = 8;

    // A stack of layers: product with Int8 weights, a bias, exp, softmax, and a sum.
    let mut b = GraphBuilder::new();
    let x0 = b.input(declared(DType::Float32), Cardinality::PerRow);
    let mut x = x0;
    let mut weights = Vec::new();
    for _ in 0..layers {
        let w = b.input(declared(DType::Int8), Cardinality::Shared);
        weights.push(w);
        let p = b.matmul(x, w).unwrap();
        let h = b.scalar(DType::Float32, 0.01).unwrap();
        let s = b.binary(BinaryOp::Mul, p, h).unwrap();
        let e = b.unary(UnaryOp::Exp, s).unwrap();
        let sm = b.softmax(e).unwrap();
        x = b.binary(BinaryOp::Add, sm, x).unwrap();
    }
    let graph = b.finish([x]).unwrap();

    let x_data: Vec<f32> = (0..rows * hidden)
        .map(|i| ((i * 13) % 19) as f32 * 0.05 - 0.4)
        .collect();
    let w_data: Vec<Vec<i8>> = (0..layers)
        .map(|l| {
            (0..hidden * hidden)
                .map(|i| ((i * 7 + l) % 23) as i8 - 11)
                .collect()
        })
        .collect();
    let mut inputs = vec![TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [hidden]),
        data: BufferView::from_slice(&x_data),
        rows,
        is_constant: false,
    }];
    for w in &w_data {
        inputs.push(TensorBatch {
            descriptor: TensorDescriptor::new(DType::Int8, [hidden, hidden]),
            data: BufferView::from_slice(w),
            rows,
            is_constant: true,
        });
    }
    let keys: Vec<Option<[u8; 16]>> = (0..inputs.len())
        .map(|i| (i > 0).then_some([i as u8; 16]))
        .collect();

    let types: Vec<_> = inputs.iter().map(|b| b.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let desc = resolved.output_descriptors()[0].clone();
    let mut out = vec![0.0f32; desc.byte_size(rows).unwrap() / 4];

    let cpu_run = |out: &mut Vec<f32>| {
        let mut outputs = [TensorBatchOutput {
            descriptor: desc.clone(),
            data: MutableBufferView::from_slice(out),
            rows,
        }];
        tensor_engine_runtime::execute_with(&resolved, &inputs, &keys, &mut outputs, None).unwrap();
    };
    cpu_run(&mut out);
    let start = Instant::now();
    let n = 20;
    for _ in 0..n {
        cpu_run(&mut out);
    }
    let cpu = start.elapsed() / n;

    let mut device = CachedDevice::new().unwrap();
    let gpu_run = |device: &mut CachedDevice, out: &mut Vec<f32>| {
        let mut outputs = [TensorBatchOutput {
            descriptor: desc.clone(),
            data: MutableBufferView::from_slice(out),
            rows,
        }];
        device
            .execute(&resolved, &inputs, &keys, &mut outputs)
            .unwrap();
    };
    gpu_run(&mut device, &mut out);
    let start = Instant::now();
    for _ in 0..n {
        gpu_run(&mut device, &mut out);
    }
    let gpu = start.elapsed() / n;
    let mut cpu_out = vec![0.0f32; out.len()];
    cpu_run(&mut cpu_out);
    let worst = out
        .iter()
        .zip(&cpu_out)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0f32, f32::max);
    println!("max abs diff {worst:e}");
    println!("hidden {hidden} rows {rows} layers {layers}: cpu {cpu:?}, gpu {gpu:?}");
}
