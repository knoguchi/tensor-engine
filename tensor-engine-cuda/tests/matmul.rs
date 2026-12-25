#![cfg(target_os = "linux")]
//! Compares the Metal kernel with the CPU backend.

use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, infer_matmul,
};
use tensor_engine_cpu::matmul as cpu_matmul;
use tensor_engine_cuda::Device;

/// The first CUDA device, or `None` with a message if there is none. Tests
/// skip the GPU when there is no device, so the workspace tests pass on
/// machines without one.
fn device() -> Option<Device> {
    match Device::new() {
        Ok(device) => Some(device),
        Err(error) => {
            eprintln!("skipped: no CUDA device: {}", error.message());
            None
        }
    }
}

/// Unit roundoff of `f32`.
const U: f64 = 1.0 / (1u64 << 24) as f64;

/// Deterministic values in roughly [-1, 1).
fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Runs the product on both backends and checks that the GPU result is within
/// the rounding error of the sum. For each element the bound is
/// `2 · (n u / (1 − n u)) · Σ |aᵢ bᵢ|`, which allows for both sums.
fn check_against_cpu(
    device: &Device,
    lhs_shape: &[usize],
    lhs_constant: bool,
    rows: usize,
    n: usize,
    m: usize,
) {
    let lhs_desc = TensorDescriptor::new(DType::Float32, lhs_shape.to_vec());
    let rhs_desc = TensorDescriptor::new(DType::Float32, [n, m]);
    let out_desc = infer_matmul(&lhs_desc, &rhs_desc).unwrap();
    let k = if lhs_shape.len() == 1 {
        1
    } else {
        lhs_shape[0]
    };

    let stored_lhs = if lhs_constant { k } else { rows * k };
    let lhs_data = values(stored_lhs * n, (rows * 31 + n) as u32);
    let rhs_data = values(n * m, (n * 7 + m) as u32);
    let lhs = TensorBatch {
        descriptor: lhs_desc.clone(),
        data: BufferView::from_slice(&lhs_data),
        rows,
        is_constant: lhs_constant,
    };
    let rhs = TensorBatch {
        descriptor: rhs_desc.clone(),
        data: BufferView::from_slice(&rhs_data),
        rows,
        is_constant: true,
    };
    let matrix = device.upload(&rhs).unwrap();

    let out_len = out_desc.byte_size(rows).unwrap() / 4;
    let mut gpu = vec![0.0f32; out_len];
    device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: out_desc.clone(),
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            },
        )
        .unwrap();

    let mut cpu = vec![0.0f32; out_len];
    cpu_matmul(
        &lhs,
        &rhs,
        &mut TensorBatchOutput {
            descriptor: out_desc,
            data: MutableBufferView::from_slice(&mut cpu),
            rows,
        },
    )
    .unwrap();

    // Each output element is the product of one stacked lhs row and one column.
    let total_rows = rows * k;
    let bound_factor = 2.0 * (n as f64 * U) / (1.0 - n as f64 * U);
    for row in 0..total_rows {
        let lhs_row = if lhs_constant { row % k } else { row };
        for col in 0..m {
            let index = row * m + col;
            let abs_sum: f64 = (0..n)
                .map(|p| (lhs_data[lhs_row * n + p] as f64 * rhs_data[p * m + col] as f64).abs())
                .sum();
            let bound = bound_factor * abs_sum + f64::MIN_POSITIVE;
            let diff = (gpu[index] as f64 - cpu[index] as f64).abs();
            assert!(
                diff <= bound,
                "shape {lhs_shape:?} constant={lhs_constant} rows={rows} n={n} m={m}: \
                 element {index} gpu {} cpu {} diff {diff} > bound {bound}",
                gpu[index],
                cpu[index]
            );
        }
    }
}

#[test]
fn matches_cpu_for_vectors_and_matrices() {
    let Some(device) = device() else { return };
    for rows in [1, 2, 13, 40] {
        for n in [1, 7, 32, 100] {
            for m in [1, 3, 16, 33] {
                check_against_cpu(&device, &[n], false, rows, n, m);
                check_against_cpu(&device, &[3, n], false, rows, n, m);
                check_against_cpu(&device, &[n], true, rows, n, m);
                check_against_cpu(&device, &[3, n], true, rows, n, m);
            }
        }
    }
}

#[test]
fn exact_for_small_integers() {
    let Some(device) = device() else { return };
    let lhs_data = [1.0f32, 2.0, 3.0, 4.0];
    let rhs_data = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0];
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        data: BufferView::from_slice(&lhs_data),
        rows: 2,
        is_constant: false,
    };
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
        data: BufferView::from_slice(&rhs_data),
        rows: 1,
        is_constant: true,
    };
    let matrix = device.upload(&rhs).unwrap();
    let mut out = [0.0f32; 6];
    device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [3]),
                data: MutableBufferView::from_slice(&mut out),
                rows: 2,
            },
        )
        .unwrap();
    assert_eq!(out, [1.0, 2.0, 3.0, 3.0, 4.0, 7.0]);
}

#[test]
fn one_device_matrix_serves_many_calls() {
    let Some(device) = device() else { return };
    let rhs_data = values(12, 9);
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [4, 3]),
        data: BufferView::from_slice(&rhs_data),
        rows: 1,
        is_constant: true,
    };
    let matrix = device.upload(&rhs).unwrap();
    assert_eq!(matrix.descriptor().shape, [4, 3]);
    for seed in 0..5 {
        let lhs_data = values(8, seed);
        let lhs = TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float32, [2, 4]),
            data: BufferView::from_slice(&lhs_data),
            rows: 1,
            is_constant: false,
        };
        let mut gpu = [0.0f32; 6];
        device
            .matmul(
                &lhs,
                &matrix,
                &mut TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [2, 3]),
                    data: MutableBufferView::from_slice(&mut gpu),
                    rows: 1,
                },
            )
            .unwrap();
        let mut expected = [0.0f32; 6];
        for i in 0..2 {
            for j in 0..3 {
                expected[i * 3 + j] = (0..4)
                    .map(|p| lhs_data[i * 4 + p] * rhs_data[p * 3 + j])
                    .sum();
            }
        }
        for (g, e) in gpu.iter().zip(expected) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
    }
}

#[test]
fn rejects_invalid_uploads_and_calls() {
    let Some(device) = device() else { return };
    let data = [1.0f32; 6];
    let rhs = |dtype, shape: &[usize], is_constant| TensorBatch {
        descriptor: TensorDescriptor::new(dtype, shape.to_vec()),
        data: BufferView::from_slice(&data),
        rows: 1,
        is_constant,
    };

    let err = device
        .upload(&rhs(DType::Float32, &[2, 3], false))
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::InputMismatch);
    let err = device
        .upload(&rhs(DType::Float64, &[2, 3], true))
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::UnsupportedDType);
    let err = device
        .upload(&rhs(DType::Float32, &[6], true))
        .err()
        .unwrap();
    assert_eq!(err.code(), ErrorCode::UnsupportedRank);

    let matrix = device.upload(&rhs(DType::Float32, &[2, 3], true)).unwrap();
    let lhs_data = [1.0f32, 2.0];
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        data: BufferView::from_slice(&lhs_data),
        rows: 1,
        is_constant: false,
    };
    let mut out = [0.0f32; 3];
    let err = device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [2]),
                data: MutableBufferView::from_slice(&mut out[..2]),
                rows: 1,
            },
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::OutputMismatch);

    let err = device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [3]),
                data: MutableBufferView::from_slice(&mut out),
                rows: 2,
            },
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::RowCountMismatch);
}
