//! Unary operators and `fill` on the GPU, against the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::{Device, Unary};

/// The largest relative error that `exp`, `sqrt` and `reciprocal` may differ by.
/// The GPU and the CPU round these functions differently.
const TOLERANCE: f32 = 1e-5;

fn check_unary(device: &Device, op: Unary, shape: &[usize], rows: usize, constant: bool) {
    let per_row: usize = shape.iter().product();
    let count = if constant { per_row } else { per_row * rows };
    // Positive values, so that `sqrt` and `reciprocal` are defined.
    let values: Vec<f32> = (0..count).map(|i| 0.25 + (i % 29) as f32 / 7.0).collect();
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(&values),
        rows,
        is_constant: constant,
    };
    let out_len = per_row * rows;

    let mut cpu = vec![0.0f32; out_len];
    let mut cpu_output = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: MutableBufferView::from_slice(&mut cpu),
        rows,
    };
    match op {
        Unary::Exp => ops::exp(&input, &mut cpu_output),
        Unary::Sqrt => ops::sqrt(&input, &mut cpu_output),
        Unary::Reciprocal => ops::reciprocal(&input, &mut cpu_output),
    }
    .unwrap();

    let mut gpu = vec![0.0f32; out_len];
    let mut gpu_output = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: MutableBufferView::from_slice(&mut gpu),
        rows,
    };
    device.unary(op, &input, &mut gpu_output).unwrap();

    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        let error = (g - c).abs() / c.abs().max(f32::MIN_POSITIVE);
        assert!(error <= TOLERANCE, "{op:?} element {i}: gpu {g}, cpu {c}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn unary_matches_the_cpu() {
    let device = Device::new().unwrap();
    for op in [Unary::Exp, Unary::Sqrt, Unary::Reciprocal] {
        check_unary(&device, op, &[4, 5], 3, false);
        check_unary(&device, op, &[7], 1, true);
        check_unary(&device, op, &[2, 3, 4], 2, false);
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn fill_matches_the_cpu() {
    let device = Device::new().unwrap();
    for (shape, rows) in [(vec![4usize, 5], 3usize), (vec![], 2), (vec![3], 1)] {
        let out_len = shape.iter().product::<usize>() * rows;
        let mut cpu = vec![0.0f32; out_len];
        let mut cpu_output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        };
        ops::fill(0.1, &mut cpu_output).unwrap();

        let mut gpu = vec![0.0f32; out_len];
        let mut gpu_output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            data: MutableBufferView::from_slice(&mut gpu),
            rows,
        };
        device.fill(0.1, &mut gpu_output).unwrap();
        assert_eq!(gpu, cpu);
    }
}
