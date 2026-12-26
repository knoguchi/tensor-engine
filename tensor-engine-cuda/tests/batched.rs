//! Matrix products with batch dimensions on the GPU, against the CPU. Needs a
//! CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::Device;

/// The largest relative error between the GPU and the CPU sums of products.
const TOLERANCE: f32 = 1e-4;

fn values(count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 13) % 19) as f32 * scale - 0.7)
        .collect()
}

fn check(
    device: &Device,
    lhs: (&[usize], usize, bool),
    rhs: (&[usize], usize, bool),
    selection: Option<(&[usize], Vec<u32>, bool)>,
    out_shape: &[usize],
    rows: usize,
) {
    let count = |shape: &[usize]| shape.iter().product::<usize>();
    let a = values(count(lhs.0) * if lhs.2 { 1 } else { lhs.1 }, 0.25);
    let b = values(count(rhs.0) * if rhs.2 { 1 } else { rhs.1 }, 0.125);
    let lhs_batch = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, lhs.0),
        data: BufferView::from_slice(&a),
        rows: lhs.1,
        is_constant: lhs.2,
    };
    let rhs_batch = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, rhs.0),
        data: BufferView::from_slice(&b),
        rows: rhs.1,
        is_constant: rhs.2,
    };
    let idx;
    let sel_batch = match &selection {
        Some((shape, values, constant)) => {
            idx = values.clone();
            Some(TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt32, *shape),
                data: BufferView::from_slice(&idx),
                rows: if *constant { 1 } else { rows },
                is_constant: *constant,
            })
        }
        None => None,
    };
    let out_len = count(out_shape) * rows;

    let mut cpu = vec![0.0f32; out_len];
    ops::matmul_nd(
        &lhs_batch,
        &rhs_batch,
        sel_batch.as_ref(),
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, out_shape),
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        },
    )
    .unwrap();

    let mut gpu = vec![0.0f32; out_len];
    device
        .matmul_nd(
            &lhs_batch,
            &rhs_batch,
            sel_batch.as_ref(),
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, out_shape),
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            },
        )
        .unwrap();

    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        let error = (g - c).abs() / c.abs().max(1.0);
        assert!(
            error <= TOLERANCE,
            "matmul_nd {out_shape:?} element {i}: gpu {g}, cpu {c}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn matmul_nd_matches_the_cpu() {
    let device = Device::new().unwrap();
    // A batch on the left, and a matrix on the right.
    check(
        &device,
        (&[2, 3, 4], 2, false),
        (&[4, 5], 2, false),
        None,
        &[2, 3, 5],
        2,
    );
    // Matrices selected from a rank 3 constant.
    check(
        &device,
        (&[3, 4], 2, false),
        (&[4, 4, 5], 1, true),
        Some((&[2], vec![2, 0], true)),
        &[2, 3, 5],
        2,
    );
    // Broadcast batch dimensions on both sides.
    check(
        &device,
        (&[1, 2, 3, 4], 1, true),
        (&[3, 1, 4, 5], 1, true),
        None,
        &[3, 2, 3, 5],
        1,
    );
}
