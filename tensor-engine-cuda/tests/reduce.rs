//! Sums along an axis and softmax on the GPU, against the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::Device;

/// The largest relative error that `exp` may differ by between the GPU and the CPU.
const TOLERANCE: f32 = 1e-5;

fn assert_close(gpu: &[f32], cpu: &[f32], what: &str) {
    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        let error = (g - c).abs() / c.abs().max(f32::MIN_POSITIVE);
        assert!(error <= TOLERANCE, "{what} element {i}: gpu {g}, cpu {c}");
    }
}

fn input_values(shape: &[usize], rows: usize, constant: bool) -> Vec<f32> {
    let per_row: usize = shape.iter().product();
    let count = if constant { per_row } else { per_row * rows };
    (0..count)
        .map(|i| ((i * 7) % 23) as f32 / 5.0 - 2.0)
        .collect()
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn reduce_sum_matches_the_cpu_on_every_axis() {
    let device = Device::new().unwrap();
    for (shape, rows, constant) in [
        (vec![4usize, 5], 3usize, false),
        (vec![2, 3, 4], 2, false),
        (vec![6], 1, true),
    ] {
        let values = input_values(&shape, rows, constant);
        let input = TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
            data: BufferView::from_slice(&values),
            rows,
            is_constant: constant,
        };
        for axis in 0..shape.len() {
            let mut out_shape = shape.clone();
            out_shape[axis] = 1;
            let out_len = out_shape.iter().product::<usize>() * rows;

            let mut cpu = vec![0.0f32; out_len];
            let mut cpu_output = TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, out_shape.clone()),
                data: MutableBufferView::from_slice(&mut cpu),
                rows,
            };
            ops::reduce_sum(&input, axis, &mut cpu_output).unwrap();

            let mut gpu = vec![0.0f32; out_len];
            let mut gpu_output = TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, out_shape),
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            };
            device.reduce_sum(&input, axis, &mut gpu_output).unwrap();
            assert_close(&gpu, &cpu, &format!("reduce_sum {shape:?} axis {axis}"));
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn softmax_matches_the_cpu() {
    let device = Device::new().unwrap();
    for (shape, rows, constant) in [
        (vec![4usize, 5], 3usize, false),
        (vec![2, 3, 8], 2, false),
        (vec![7], 1, true),
    ] {
        let values = input_values(&shape, rows, constant);
        let input = TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
            data: BufferView::from_slice(&values),
            rows,
            is_constant: constant,
        };
        let out_len = shape.iter().product::<usize>() * rows;

        let mut cpu = vec![0.0f32; out_len];
        let mut cpu_output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        };
        ops::softmax(&input, &mut cpu_output).unwrap();

        let mut gpu = vec![0.0f32; out_len];
        let mut gpu_output = TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
            data: MutableBufferView::from_slice(&mut gpu),
            rows,
        };
        device.softmax(&input, &mut gpu_output).unwrap();
        assert_close(&gpu, &cpu, &format!("softmax {shape:?}"));
    }
}
