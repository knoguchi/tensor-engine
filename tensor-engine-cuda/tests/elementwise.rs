//! Elementwise operators on the GPU, against the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::{Device, Elementwise};

fn batch<'a>(
    shape: &[usize],
    rows: usize,
    is_constant: bool,
    values: &'a [f32],
) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(values),
        rows,
        is_constant,
    }
}

/// Runs `op` on the GPU and on the CPU, and checks that the results are equal.
fn check(
    device: &Device,
    op: Elementwise,
    lhs: (&[usize], usize, bool),
    rhs: (&[usize], usize, bool),
    rows: usize,
    out_shape: &[usize],
) {
    let count = |shape: &[usize]| shape.iter().product::<usize>();
    let a: Vec<f32> = (0..count(lhs.0) * if lhs.2 { 1 } else { lhs.1 })
        .map(|i| (i % 17) as f32 / 4.0 - 2.0)
        .collect();
    let b: Vec<f32> = (0..count(rhs.0) * if rhs.2 { 1 } else { rhs.1 })
        .map(|i| (i % 11) as f32 / 3.0 - 1.5)
        .collect();
    let lhs_batch = batch(lhs.0, lhs.1, lhs.2, &a);
    let rhs_batch = batch(rhs.0, rhs.1, rhs.2, &b);
    let out_len = count(out_shape) * rows;

    let mut cpu = vec![0.0f32; out_len];
    let mut cpu_output = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, out_shape),
        data: MutableBufferView::from_slice(&mut cpu),
        rows,
    };
    match op {
        Elementwise::Add => ops::add(&lhs_batch, &rhs_batch, &mut cpu_output),
        Elementwise::Mul => ops::mul(&lhs_batch, &rhs_batch, &mut cpu_output),
    }
    .unwrap();

    let mut gpu = vec![0.0f32; out_len];
    let mut gpu_output = TensorBatchOutput {
        descriptor: TensorDescriptor::new(DType::Float32, out_shape),
        data: MutableBufferView::from_slice(&mut gpu),
        rows,
    };
    device
        .elementwise(op, &lhs_batch, &rhs_batch, &mut gpu_output)
        .unwrap();

    assert_eq!(gpu, cpu, "{op:?} {:?} {:?} rows {rows}", lhs.0, rhs.0);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn elementwise_matches_the_cpu_with_broadcasting() {
    let device = Device::new().unwrap();
    for op in [Elementwise::Add, Elementwise::Mul] {
        // Same shapes, several rows.
        check(
            &device,
            op,
            (&[4, 5], 3, false),
            (&[4, 5], 3, false),
            3,
            &[4, 5],
        );
        // A row vector against a matrix, and a column against a matrix.
        check(
            &device,
            op,
            (&[1, 5], 3, false),
            (&[4, 5], 3, false),
            3,
            &[4, 5],
        );
        check(
            &device,
            op,
            (&[4, 1], 3, false),
            (&[4, 5], 3, false),
            3,
            &[4, 5],
        );
        // A constant operand is shared by all rows.
        check(
            &device,
            op,
            (&[4, 5], 3, false),
            (&[5], 1, true),
            3,
            &[4, 5],
        );
        // A vector against a rank 3 tensor, and a scalar.
        check(
            &device,
            op,
            (&[2, 3, 4], 2, false),
            (&[4], 1, true),
            2,
            &[2, 3, 4],
        );
        check(&device, op, (&[], 1, true), (&[2, 3], 2, false), 2, &[2, 3]);
    }
}
