// Benchmark: elementwise add and mul, GPU (with host copies) against CPU. Not committed.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::{Device, Elementwise};

fn main() {
    let device = Device::new().expect("open the GPU");
    for &(rows, n) in &[(1usize, 1024usize), (128, 1024), (2048, 4096)] {
        let a: Vec<f32> = (0..rows * n).map(|i| (i % 17) as f32 / 4.0).collect();
        let b: Vec<f32> = (0..n).map(|i| (i % 11) as f32 / 3.0).collect();
        let lhs = TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n]),
            data: BufferView::from_slice(&a),
            rows,
            is_constant: false,
        };
        let rhs = TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [n]),
            data: BufferView::from_slice(&b),
            rows: 1,
            is_constant: true,
        };
        let iters = if rows * n > 100_000 { 200 } else { 2000 };
        for (name, op) in [("add", Elementwise::Add), ("mul", Elementwise::Mul)] {
            let mut out = vec![0.0f32; rows * n];
            let mut output = TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [n]),
                data: MutableBufferView::from_slice(&mut out),
                rows,
            };
            device.elementwise(op, &lhs, &rhs, &mut output).unwrap();
            let t = Instant::now();
            for _ in 0..iters {
                device.elementwise(op, &lhs, &rhs, &mut output).unwrap();
            }
            let gpu = t.elapsed().as_secs_f64() / iters as f64;

            let mut cpu_out = vec![0.0f32; rows * n];
            let mut cpu_output = TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [n]),
                data: MutableBufferView::from_slice(&mut cpu_out),
                rows,
            };
            let f = |o: &mut TensorBatchOutput<'_>| {
                match op {
                    Elementwise::Add => ops::add(&lhs, &rhs, o),
                    Elementwise::Mul => ops::mul(&lhs, &rhs, o),
                }
                .unwrap()
            };
            f(&mut cpu_output);
            let t = Instant::now();
            for _ in 0..iters {
                f(&mut cpu_output);
            }
            let cpu = t.elapsed().as_secs_f64() / iters as f64;
            println!(
                "{name} rows {rows:5} n {n:5}: gpu {:9.1} us  cpu {:9.1} us  ratio cpu/gpu {:5.2}",
                gpu * 1e6,
                cpu * 1e6,
                cpu / gpu
            );
        }
    }
}
