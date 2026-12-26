// Benchmark of every GPU operator so far, against the CPU, per call. GPU
// calls include the host copies. Not committed.
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::{Device, Elementwise, Unary};

fn time(iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    t.elapsed().as_secs_f64() / iters as f64 * 1e6
}

fn out_of(out: &mut [f32], shape: [usize; 1], rows: usize) -> TensorBatchOutput<'_> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: MutableBufferView::from_slice(out),
        rows,
    }
}

fn main() {
    let device = Device::new().expect("open the GPU");
    println!("| op | rows | n | gpu us | cpu us | cpu/gpu |");
    for &(rows, n) in &[(1usize, 1024usize), (128, 1024), (2048, 4096)] {
        let iters = if rows * n > 100_000 { 100 } else { 1000 };
        let a: Vec<f32> = (0..rows * n).map(|i| (i % 17) as f32 / 8.0 + 0.5).collect();
        let b: Vec<f32> = (0..n).map(|i| (i % 11) as f32 / 3.0 + 0.5).collect();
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
        let mut out = vec![0.0f32; rows * n];
        let mut cpu_out = vec![0.0f32; rows * n];

        macro_rules! bench {
            ($name:expr, $gpu:expr, $cpu:expr) => {{
                let gpu_us = time(iters, || {
                    let mut o = out_of(&mut out, [n], rows);
                    $gpu(&mut o);
                });
                let cpu_us = time(iters, || {
                    let mut o = out_of(&mut cpu_out, [n], rows);
                    $cpu(&mut o);
                });
                println!(
                    "| {} | {rows} | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                    $name,
                    cpu_us / gpu_us
                );
            }};
        }
        bench!(
            "add",
            |o: &mut TensorBatchOutput<'_>| device
                .elementwise(Elementwise::Add, &lhs, &rhs, o)
                .unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::add(&lhs, &rhs, o).unwrap()
        );
        bench!(
            "mul",
            |o: &mut TensorBatchOutput<'_>| device
                .elementwise(Elementwise::Mul, &lhs, &rhs, o)
                .unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::mul(&lhs, &rhs, o).unwrap()
        );
        bench!(
            "exp",
            |o: &mut TensorBatchOutput<'_>| device.unary(Unary::Exp, &lhs, o).unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::exp(&lhs, o).unwrap()
        );
        bench!(
            "sqrt",
            |o: &mut TensorBatchOutput<'_>| device.unary(Unary::Sqrt, &lhs, o).unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::sqrt(&lhs, o).unwrap()
        );
        bench!(
            "reciprocal",
            |o: &mut TensorBatchOutput<'_>| device.unary(Unary::Reciprocal, &lhs, o).unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::reciprocal(&lhs, o).unwrap()
        );
        bench!(
            "softmax",
            |o: &mut TensorBatchOutput<'_>| device.softmax(&lhs, o).unwrap(),
            |o: &mut TensorBatchOutput<'_>| ops::softmax(&lhs, o).unwrap()
        );
        // View operators on [rows, n] f32.
        {
            let half = n / 2;
            let idx_values: Vec<u32> = (0..4u32).map(|i| i * 7 % n as u32).collect();
            let idx = TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt32, [4]),
                data: BufferView::from_slice(&idx_values),
                rows: 1,
                is_constant: true,
            };
            let mut vout = vec![0.0f32; rows * half];
            let gpu_us = time(iters, || {
                let mut o = out_of(&mut vout, [half], rows);
                device.slice(&lhs, 0, 0, &mut o).unwrap();
            });
            let cpu_us = time(iters, || {
                let mut o = out_of(&mut cpu_out[..rows * half], [half], rows);
                ops::slice(&lhs, 0, 0, &mut o).unwrap();
            });
            println!(
                "| slice | {rows} | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                cpu_us / gpu_us
            );
            let mut gout = vec![0.0f32; rows * 4];
            let gather_gpu = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [4]),
                    data: MutableBufferView::from_slice(&mut gout),
                    rows,
                };
                device.gather(&lhs, &idx, 0, &mut o).unwrap_or(());
            });
            let gather_cpu = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [4]),
                    data: MutableBufferView::from_slice(&mut gout),
                    rows,
                };
                ops::gather(&lhs, &idx, 0, &mut o).unwrap();
            });
            println!(
                "| gather | {rows} | {n} | {gather_gpu:.1} | {gather_cpu:.1} | {:.2} |",
                gather_cpu / gather_gpu
            );
        }
        // Dequantize, top-k, and batched matmul.
        {
            let i8s: Vec<i8> = (0..rows * n).map(|i| (i % 100) as i8 - 50).collect();
            let i8_in = TensorBatch {
                descriptor: TensorDescriptor::new(DType::Int8, [n]),
                data: BufferView::from_slice(&i8s),
                rows,
                is_constant: false,
            };
            let mut dq = vec![0.0f32; rows * n];
            let gpu_us = time(iters, || {
                let mut o = out_of(&mut dq, [n], rows);
                device.dequantize(&i8_in, &mut o).unwrap();
            });
            let cpu_us = time(iters, || {
                let mut o = out_of(&mut cpu_out, [n], rows);
                ops::dequantize(&i8_in, &mut o).unwrap();
            });
            println!(
                "| dequantize | {rows} | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                cpu_us / gpu_us
            );

            let mut tk = vec![0.0f32; rows * 4];
            let gpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [4]),
                    data: MutableBufferView::from_slice(&mut tk),
                    rows,
                };
                device.top_k_values(&lhs, &mut o).unwrap();
            });
            let cpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [4]),
                    data: MutableBufferView::from_slice(&mut tk),
                    rows,
                };
                ops::top_k_values(&lhs, &mut o).unwrap();
            });
            println!(
                "| top_k_values | {rows} | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                cpu_us / gpu_us
            );

            let w: Vec<f32> = (0..n * 64).map(|i| (i % 7) as f32 * 0.1).collect();
            let wm = TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [n, 64]),
                data: BufferView::from_slice(&w),
                rows: 1,
                is_constant: true,
            };
            let lhs_m = TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [rows, n]),
                data: BufferView::from_slice(&a),
                rows: 1,
                is_constant: false,
            };
            let mut mm = vec![0.0f32; rows * 64];
            let gpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [rows, 64]),
                    data: MutableBufferView::from_slice(&mut mm),
                    rows: 1,
                };
                device.matmul_nd(&lhs_m, &wm, None, &mut o).unwrap();
            });
            let cpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [rows, 64]),
                    data: MutableBufferView::from_slice(&mut mm),
                    rows: 1,
                };
                ops::matmul_nd(&lhs_m, &wm, None, &mut o).unwrap();
            });
            println!(
                "| matmul_nd {rows}x{n}x64 | 1 | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                cpu_us / gpu_us
            );
        }
        // Quantized right operands of the batched matmul.
        {
            let i8w: Vec<i8> = (0..n * 64)
                .map(|i| ((i % 200) as i32 - 100) as i8)
                .collect();
            let wi8 = TensorBatch {
                descriptor: TensorDescriptor::new(DType::Int8, [n, 64]),
                data: BufferView::from_slice(&i8w),
                rows: 1,
                is_constant: true,
            };
            let lhs_m = TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [rows, n]),
                data: BufferView::from_slice(&a),
                rows: 1,
                is_constant: false,
            };
            let mut mm = vec![0.0f32; rows * 64];
            let gpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [rows, 64]),
                    data: MutableBufferView::from_slice(&mut mm),
                    rows: 1,
                };
                device.matmul_nd(&lhs_m, &wi8, None, &mut o).unwrap();
            });
            let cpu_us = time(iters, || {
                let mut o = TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [rows, 64]),
                    data: MutableBufferView::from_slice(&mut mm),
                    rows: 1,
                };
                ops::matmul_nd(&lhs_m, &wi8, None, &mut o).unwrap();
            });
            println!(
                "| matmul_nd int8 {rows}x{n}x64 | 1 | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
                cpu_us / gpu_us
            );
        }
        let mut sums = vec![0.0f32; rows];
        let gpu_us = time(iters, || {
            let mut o = out_of(&mut sums, [1], rows);
            device.reduce_sum(&lhs, 0, &mut o).unwrap();
        });
        let cpu_us = time(iters, || {
            let mut o = out_of(&mut sums, [1], rows);
            ops::reduce_sum(&lhs, 0, &mut o).unwrap();
        });
        println!(
            "| reduce_sum | {rows} | {n} | {gpu_us:.1} | {cpu_us:.1} | {:.2} |",
            cpu_us / gpu_us
        );
    }
}
