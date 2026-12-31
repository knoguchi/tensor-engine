#![cfg(target_os = "linux")]
//! Compares CUDA products with the CPU backend.

use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, infer_matmul,
};
use tensor_engine_cpu::matmul as cpu_matmul;
use tensor_engine_cuda::Device;

// Capture needs exclusive use of the primary context. Other tests can
// still use the default stream concurrently with each other.
static CONTEXT: std::sync::RwLock<()> = std::sync::RwLock::new(());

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
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn matches_cpu_for_vectors_and_matrices() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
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
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn exact_for_small_integers() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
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
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn one_device_matrix_serves_many_calls() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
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
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn rejects_invalid_uploads_and_calls() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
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
        .upload(&rhs(DType::UInt32, &[2, 3], true))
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

/// Unit roundoff of `f64`.
const U64: f64 = 1.0 / (1u64 << 53) as f64;

fn values64(len: usize, seed: u32) -> Vec<f64> {
    values(len, seed).into_iter().map(f64::from).collect()
}

/// Compares the `Float64` kernel with the CPU, within the same bound as for
/// `f32` but with the unit roundoff of `f64`.
fn check_f64_against_cpu(
    device: &Device,
    lhs_shape: &[usize],
    lhs_constant: bool,
    rows: usize,
    n: usize,
    m: usize,
) {
    let lhs_desc = TensorDescriptor::new(DType::Float64, lhs_shape.to_vec());
    let rhs_desc = TensorDescriptor::new(DType::Float64, [n, m]);
    let out_desc = infer_matmul(&lhs_desc, &rhs_desc).unwrap();
    let k = if lhs_shape.len() == 1 {
        1
    } else {
        lhs_shape[0]
    };

    let stored_lhs = if lhs_constant { k } else { rows * k };
    let lhs_data = values64(stored_lhs * n, (rows * 31 + n) as u32);
    let rhs_data = values64(n * m, (n * 7 + m) as u32);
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

    let out_len = out_desc.byte_size(rows).unwrap() / 8;
    let mut gpu = vec![0.0f64; out_len];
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

    let mut cpu = vec![0.0f64; out_len];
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

    let total_rows = rows * k;
    let bound_factor = 2.0 * (n as f64 * U64) / (1.0 - n as f64 * U64);
    for row in 0..total_rows {
        let lhs_row = if lhs_constant { row % k } else { row };
        for col in 0..m {
            let index = row * m + col;
            let abs_sum: f64 = (0..n)
                .map(|p| (lhs_data[lhs_row * n + p] * rhs_data[p * m + col]).abs())
                .sum();
            let bound = bound_factor * abs_sum + f64::MIN_POSITIVE;
            let diff = (gpu[index] - cpu[index]).abs();
            assert!(
                diff <= bound,
                "f64 shape {lhs_shape:?} constant={lhs_constant} rows={rows} n={n} m={m}: \
                 element {index} gpu {} cpu {} diff {diff} > bound {bound}",
                gpu[index],
                cpu[index]
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn float64_matches_cpu_for_vectors_and_matrices() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    for rows in [1, 2, 13, 40] {
        for n in [1, 7, 32, 100] {
            for m in [1, 3, 16, 33] {
                check_f64_against_cpu(&device, &[n], false, rows, n, m);
                check_f64_against_cpu(&device, &[3, n], false, rows, n, m);
                check_f64_against_cpu(&device, &[n], true, rows, n, m);
                check_f64_against_cpu(&device, &[3, n], true, rows, n, m);
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn float64_rejects_mixed_types() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    let rhs_data = [1.0f64; 6];
    let matrix = device
        .upload(&TensorBatch {
            descriptor: TensorDescriptor::new(DType::Float64, [2, 3]),
            data: BufferView::from_slice(&rhs_data),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let lhs_data = [1.0f32, 2.0];
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        data: BufferView::from_slice(&lhs_data),
        rows: 1,
        is_constant: false,
    };
    let mut out = [0.0f64; 3];
    let err = device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float64, [3]),
                data: MutableBufferView::from_slice(&mut out),
                rows: 1,
            },
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::DTypeMismatch);
}

use tensor_engine_core::Q8Block;

/// Weights for the 8-bit tests.
enum Weights {
    Int8(Vec<i8>),
    /// Column-major blocks: column `j` is `blocks` blocks from `j * blocks`.
    Q8(Vec<Q8Block>),
}

impl Weights {
    fn descriptor(&self, shape: [usize; 2]) -> TensorDescriptor {
        match self {
            Weights::Int8(_) => TensorDescriptor::new(DType::Int8, shape),
            Weights::Q8(_) => TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, shape),
        }
    }

    /// The weight at row `i` and column `j`, as the kernels read it.
    fn dense(&self, n: usize, m: usize, i: usize, j: usize) -> f64 {
        match self {
            Weights::Int8(values) => f64::from(values[i * m + j]),
            Weights::Q8(blocks) => {
                let blocks_per_column = n / 32;
                let block = &blocks[j * blocks_per_column + i / 32];
                let scale = f16_to_f64(u16::from_le_bytes(block.scale));
                scale * f64::from(block.values[i % 32])
            }
        }
    }
}

/// Converts a half-precision number given as bits. Only the values that
/// `f16_bits` produces are needed here.
fn f16_to_f64(bits: u16) -> f64 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x3ff);
    let magnitude = if exponent == 0 {
        mantissa * 2f64.powi(-24)
    } else {
        (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
    };
    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Half-precision bits of `value`, which must have at most 10 mantissa bits.
fn f16_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let exponent = value.log2().floor() as i32;
    let mantissa = (value / 2f32.powi(exponent) - 1.0) * 1024.0;
    (((exponent + 15) as u16) << 10) | (mantissa as u16)
}

/// Random `Q8_0` weights of shape `[n, m]`, with scales that are exact in
/// half precision.
fn q8_weights(n: usize, m: usize, seed: u32) -> Vec<Q8Block> {
    let raw = values(n * m, seed);
    let blocks_per_column = n / 32;
    let mut blocks = Vec::with_capacity(m * blocks_per_column);
    for j in 0..m {
        for b in 0..blocks_per_column {
            let scale = f32::from(((b + j) % 31 + 1) as u8) / 16.0;
            let mut block = Q8Block {
                scale: f16_bits(scale).to_le_bytes(),
                values: [0; 32],
            };
            for (i, value) in block.values.iter_mut().enumerate() {
                let index = (j * n + b * 32 + i) % raw.len();
                *value = (raw[index] * 127.0) as i8;
            }
            blocks.push(block);
        }
    }
    blocks
}

fn int8_weights(n: usize, m: usize, seed: u32) -> Vec<i8> {
    values(n * m, seed)
        .into_iter()
        .map(|v| (v * 127.0) as i8)
        .collect()
}

/// Compares the GPU with the CPU for an 8-bit right operand. Both round the
/// left operand with the same steps, so the only difference is in the order
/// of the floating-point sums. The bound allows for that and no more.
fn check_8bit_against_cpu(
    device: &Device,
    weights: &Weights,
    lhs_shape: &[usize],
    lhs_constant: bool,
    rows: usize,
    n: usize,
    m: usize,
) {
    let lhs_desc = TensorDescriptor::new(DType::Float32, lhs_shape.to_vec());
    let rhs_desc = weights.descriptor([n, m]);
    let out_desc = infer_matmul(&lhs_desc, &rhs_desc).unwrap();
    let k = if lhs_shape.len() == 1 {
        1
    } else {
        lhs_shape[0]
    };

    let stored_lhs = if lhs_constant { k } else { rows * k };
    let lhs_data = values(stored_lhs * n, (rows * 17 + n) as u32);
    let lhs = TensorBatch {
        descriptor: lhs_desc.clone(),
        data: BufferView::from_slice(&lhs_data),
        rows,
        is_constant: lhs_constant,
    };
    let rhs = match weights {
        Weights::Int8(values) => TensorBatch {
            descriptor: rhs_desc.clone(),
            data: BufferView::from_slice(values),
            rows,
            is_constant: true,
        },
        Weights::Q8(blocks) => TensorBatch {
            descriptor: rhs_desc.clone(),
            data: BufferView::from_slice(blocks),
            rows,
            is_constant: true,
        },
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

    let total_rows = rows * k;
    for row in 0..total_rows {
        let lhs_row = if lhs_constant { row % k } else { row };
        for col in 0..m {
            let index = row * m + col;
            let abs_sum: f64 = (0..n)
                .map(|p| {
                    f64::from(lhs_data[lhs_row * n + p]).abs() * weights.dense(n, m, p, col).abs()
                })
                .sum();
            let bound = 1e-4 * abs_sum + 1e-6;
            let diff = (f64::from(gpu[index]) - f64::from(cpu[index])).abs();
            assert!(
                diff <= bound,
                "{:?} shape {lhs_shape:?} constant={lhs_constant} rows={rows} n={n} m={m}: \
                 element {index} gpu {} cpu {} diff {diff} > bound {bound}",
                weights.descriptor([n, m]),
                gpu[index],
                cpu[index]
            );
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn int8_matches_cpu() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    // Complete K groups, partially populated blocks, and repeated LHS rows.
    for (rows, n, m) in [(8, 32, 32), (17, 96, 160), (32, 128, 128), (19, 1024, 64)] {
        let weights = Weights::Int8(int8_weights(n, m, 173));
        check_8bit_against_cpu(&device, &weights, &[n], false, rows, n, m);
        check_8bit_against_cpu(&device, &weights, &[3, n], true, rows, n, m);
    }
    for rows in [1, 2, 13, 40] {
        for n in [1, 7, 32, 100] {
            for m in [1, 3, 16, 33] {
                let weights = Weights::Int8(int8_weights(n, m, (n * 7 + m) as u32));
                check_8bit_against_cpu(&device, &weights, &[n], false, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[3, n], false, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[n], true, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[3, n], true, rows, n, m);
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn q8_matches_cpu() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    for rows in [1, 2, 13, 40] {
        for n in [32, 64, 96] {
            for m in [1, 3, 16, 33] {
                let weights = Weights::Q8(q8_weights(n, m, (n * 5 + m) as u32));
                check_8bit_against_cpu(&device, &weights, &[n], false, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[3, n], false, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[n], true, rows, n, m);
                check_8bit_against_cpu(&device, &weights, &[3, n], true, rows, n, m);
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn nan_in_a_group_gives_nan_for_the_row() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    let weights = Weights::Int8(int8_weights(32, 2, 3));
    let Weights::Int8(ref w) = weights else {
        unreachable!()
    };
    let mut lhs_data = values(32, 4);
    lhs_data[5] = f32::NAN;
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [32]),
        data: BufferView::from_slice(&lhs_data),
        rows: 1,
        is_constant: false,
    };
    let matrix = device
        .upload(&TensorBatch {
            descriptor: TensorDescriptor::new(DType::Int8, [32, 2]),
            data: BufferView::from_slice(w),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let mut out = [0.0f32; 2];
    device
        .matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [2]),
                data: MutableBufferView::from_slice(&mut out),
                rows: 1,
            },
        )
        .unwrap();
    assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn q81_dense_tiles_tails_and_reuse() {
    let _context = CONTEXT.read().unwrap();
    let device = Device::new().unwrap();
    assert!(device.q81_gemm().select(1, 33, 32).is_none());
    assert!(device.q81_gemm().select(65535 * 32 + 1, 32, 1).is_none());
    for (m, k, n) in [
        (3, 32, 1),
        (33, 96, 53),
        (37, 128, 32),
        (129, 128, 64),
        (513, 128, 128),
    ] {
        let blocks = q8_weights(k, n, 55);
        let matrix = device
            .upload_q81(&TensorBatch {
                descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [k, n]),
                data: BufferView::from_slice(&blocks),
                rows: 1,
                is_constant: true,
            })
            .unwrap();
        // Exact half scales. The quarter values exercise ties away from
        // zero, which differ from the standard Q8_0 matmul contract.
        let x: Vec<f32> = (0..m * k)
            .map(|i| {
                if i / k == 1 {
                    0.
                } else if i % 32 == 0 {
                    63.5
                } else {
                    (i % 31) as f32 * 0.25 - 3.75
                }
            })
            .collect();
        let mut expected = vec![0f32; m * n];
        for (row, input) in x.chunks_exact(k).enumerate() {
            for col in 0..n {
                let mut sum = 0f32;
                for (b, chunk) in input.as_chunks::<32>().0.iter().enumerate() {
                    let block = &blocks[col * (k / 32) + b];
                    let dot: i32 = chunk
                        .iter()
                        .zip(block.values)
                        .map(|(v, w)| (v * 2.).round() as i32 * i32::from(w))
                        .sum();
                    sum = (dot as f32).mul_add(block.scale() * 0.5, sum);
                }
                expected[row * n + col] = sum;
            }
        }
        for constant in [false, true] {
            let rows = if constant { 2 } else { m };
            let shape = |width| {
                if constant {
                    vec![m, width]
                } else {
                    vec![width]
                }
            };
            let mut out = vec![f32::NAN; if constant { 2 * m * n } else { m * n }];
            device
                .matmul(
                    &TensorBatch {
                        descriptor: TensorDescriptor::new(DType::Float32, shape(k)),
                        data: BufferView::from_slice(&x),
                        rows,
                        is_constant: constant,
                    },
                    &matrix,
                    &mut TensorBatchOutput {
                        descriptor: TensorDescriptor::new(DType::Float32, shape(n)),
                        data: MutableBufferView::from_slice(&mut out),
                        rows,
                    },
                )
                .unwrap();
            for batch in out.chunks_exact(m * n) {
                assert_eq!(
                    batch.iter().zip(&expected).position(|(a, b)| a != b),
                    None,
                    "M={m}, K={k}, N={n}, constant={constant}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_q81_preserves_order_and_rejects_invalid_routes() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_cuda::GroupLayout;
    let gpu = Device::new().unwrap();
    let (groups, k, n) = (4, 64, 192);
    let blocks = q8_weights(k, groups * n, 31);
    let weights = TensorBatch {
        descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [groups, k, n]),
        data: BufferView::from_slice(&blocks),
        rows: 1,
        is_constant: true,
    };
    let bank = gpu.upload_grouped_q81(&weights).unwrap();
    assert!(GroupLayout::new(0, 1).is_none());
    assert!(GroupLayout::new(1, 65535).is_none());
    assert!(GroupLayout::new(u32::MAX, 1).is_none());
    assert_eq!(
        GroupLayout::new(8193, 4).unwrap().words(),
        8193 + 2 * 132 * 66
    );
    assert!(gpu.grouped_matmul_q81(&[1.; 64], &bank, &[4]).is_err());
    assert!(
        gpu.grouped_matmul_q81(&[1.; 128], &bank, &[0, 1, 2])
            .is_err()
    );
    assert!(gpu.grouped_matmul_q81(&[1.; 63], &bank, &[0]).is_err());
    // Repeated IDs, unused groups, a partially populated third chunk and
    // a 64-column tail. A single nonzero per row isolates the selected column.
    for (rows, repeats) in [(1, 1), (65, 2), (4096, 1), (4097, 1), (8193, 2)] {
        let mut x = vec![0.; rows * k];
        for i in 0..rows {
            x[i * k + i % k] = 127.;
        }
        let ids: Vec<_> = (0..rows * repeats)
            .map(|i| if i % 7 == 1 { 2 } else { 0 })
            .collect();
        let out = gpu.grouped_matmul_q81(&x, &bank, &ids).unwrap();
        assert_eq!(out.len(), ids.len() * n);
        for (i, &id) in ids.iter().enumerate() {
            let j = (i / repeats) % k;
            for col in 0..n {
                let block = &blocks[(id as usize * n + col) * (k / 32) + j / 32];
                let expected = 127. * block.scale() * f32::from(block.values[j % 32]);
                assert_eq!(out[i * n + col], expected, "route {i}, column {col}");
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_q81_device_feeds_graph_reduction() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_ir::Graph;
    use tensor_engine_runtime::{Device as Runtime, DeviceOp, Operand};
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 13);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let mut x = [0.; 128];
    x[1] = 127.;
    x[66] = 127.;
    let ids = [1, 0, 1, 1];
    let products = gpu.grouped_matmul_q81_device(&x, &bank, &ids).unwrap();
    assert!(products.is_on(&gpu));
    let graph: Graph = "(graph (per_row x Float32) (output (reduce_sum x 0)))"
        .parse()
        .unwrap();
    let input = TensorDescriptor::new(DType::Float32, [2, 64]);
    let resolved = graph.resolve(std::slice::from_ref(&input)).unwrap();
    let id = graph.outputs()[0];
    let op = DeviceOp {
        id,
        node: graph.node(id),
        operands: &[Operand {
            descriptor: &input,
            offset: 0,
            is_constant: false,
            is_converted: false,
        }],
        output: resolved.descriptor(id).unwrap(),
        rows: 2,
    };
    let mut other = Device::new().unwrap();
    assert!(other.enqueue(&op, &[&products]).is_err());
    assert!(other.grouped_matmul_q81_device(&x, &bank, &ids).is_err());
    let result = gpu.enqueue(&op, &[&products]).unwrap();
    drop(products);
    drop(bank);
    let out = gpu.graph_stream().clone_dtoh(result.values()).unwrap();
    gpu.finish().unwrap();
    assert_eq!(out.len(), 128);
    for (i, &v) in out.iter().enumerate() {
        let r = i / 64;
        let expected: f32 = ids[2 * r..2 * r + 2]
            .iter()
            .map(|&id| {
                let b = &blocks[(id as usize * 64 + i % 64) * 2];
                127. * b.scale() * f32::from(b.values[1 + r])
            })
            .sum();
        assert_eq!(v, expected);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_q81_graph_inputs_and_deferred_errors() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let mut other = Device::new().unwrap();
    let blocks = q8_weights(64, 3 * 64, 29);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [3, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let x = values(64 * 4097, 9);
    let ids: Vec<u32> = (0..8194).map(|i| (i / 5) % 3).collect();
    let expected = gpu.grouped_matmul_q81(&x, &bank, &ids).unwrap();
    let a = Runtime::upload(&mut gpu, BufferView::from_slice(&x)).unwrap();
    let b = Runtime::upload(&mut gpu, BufferView::from_slice(&ids)).unwrap();
    let foreign = Runtime::upload(&mut other, BufferView::from_slice(&ids)).unwrap();
    let short = Runtime::upload(&mut gpu, BufferView::from_bytes(&[0; 3])).unwrap();
    let empty = Runtime::upload(&mut gpu, BufferView::from_bytes(&[])).unwrap();
    for (left, right) in [
        (&a, &foreign),
        (&foreign, &b),
        (&short, &b),
        (&a, &short),
        (&a, &empty),
        (&empty, &b),
        (&b, &a),
    ] {
        assert!(gpu.enqueue_grouped_q81(left, &bank, right).is_err());
    }

    let mut bad = ids.clone();
    bad[8193] = u32::MAX;
    let bad = Runtime::upload(&mut gpu, BufferView::from_slice(&bad)).unwrap();
    gpu.enqueue_grouped_q81(&a, &bank, &bad).unwrap();
    gpu.enqueue_grouped_q81(&a, &bank, &b).unwrap();
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);

    let first = gpu.enqueue_grouped_q81(&a, &bank, &b).unwrap();
    let second = gpu.enqueue_grouped_q81(&first, &bank, &b).unwrap();
    drop(a);
    drop(b);
    gpu.finish().unwrap();
    assert_eq!(
        gpu.graph_stream().clone_dtoh(first.values()).unwrap(),
        expected
    );
    let next = gpu.grouped_matmul_q81(&expected, &bank, &ids).unwrap();
    assert_eq!(
        gpu.graph_stream().clone_dtoh(second.values()).unwrap(),
        next
    );
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_q81_chain_checks_widths_and_preserves_routes() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let bank = |k, n| {
        let blocks = q8_weights(k, 2 * n, 17);
        gpu.upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, k, n]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap()
    };
    let up = bank(64, 128);
    let smaller = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [1, 128, 64]),
            data: BufferView::from_slice(&q8_weights(128, 64, 13)),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let down = bank(128, 64);
    let x = values(128, 7);
    let a = [1u32, 0, 0, 1];
    let b = [0u32, 1, 1, 1];
    let y = gpu.grouped_matmul_q81(&x, &up, &a).unwrap();
    let expected = gpu.grouped_matmul_q81(&y, &down, &b).unwrap();
    let x = Runtime::upload(&mut gpu, BufferView::from_slice(&x)).unwrap();
    let a = Runtime::upload(&mut gpu, BufferView::from_slice(&a)).unwrap();
    let b = Runtime::upload(&mut gpu, BufferView::from_slice(&b)).unwrap();
    let bad = Runtime::upload(&mut gpu, BufferView::from_slice(&[0u32, 1, 2, 1])).unwrap();
    assert!(gpu.enqueue_grouped_q81_chain(&x, &[]).is_err());
    // Even for the same ID buffer a smaller bank must check the IDs again.
    gpu.enqueue_grouped_q81_chain(&x, &[(&up, &a), (&smaller, &a)])
        .unwrap();
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    // A flat reinterpretation as twice as many 64-wide rows would fit these IDs.
    let more = Runtime::upload(&mut gpu, BufferView::from_slice(&[0u32; 8])).unwrap();
    assert!(
        gpu.enqueue_grouped_q81_chain(&x, &[(&up, &bad), (&up, &more)])
            .is_err()
    );
    gpu.finish().unwrap();
    gpu.enqueue_grouped_q81_chain(&x, &[(&up, &a), (&down, &bad), (&up, &a)])
        .unwrap();
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    let result = gpu
        .enqueue_grouped_q81_chain(&x, &[(&up, &a), (&down, &b)])
        .unwrap();
    gpu.finish().unwrap();
    assert_eq!(
        gpu.graph_stream().clone_dtoh(result.values()).unwrap(),
        expected
    );
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_q81_chain_sum_reduces_all_descendants() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let x = values(3 * 64, 5);
    let a = [0u32, 1, 1, 1, 0, 0];
    let b = [0u32, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1];
    let y = gpu.grouped_matmul_q81(&x, &bank, &a).unwrap();
    let z = gpu.grouped_matmul_q81(&y, &bank, &b).unwrap();
    let x = Runtime::upload(&mut gpu, BufferView::from_slice(&x)).unwrap();
    let a = Runtime::upload(&mut gpu, BufferView::from_slice(&a)).unwrap();
    let b = Runtime::upload(&mut gpu, BufferView::from_slice(&b)).unwrap();
    let one = Runtime::upload(&mut gpu, BufferView::from_slice(&[1u32, 0, 1])).unwrap();
    let bad = Runtime::upload(&mut gpu, BufferView::from_slice(&[1u32, 0, 2])).unwrap();
    assert!(gpu.enqueue_grouped_q81_chain_sum(&x, &[]).is_err());
    gpu.enqueue_grouped_q81_chain_sum(&x, &[(&bank, &bad), (&bank, &a)])
        .unwrap();
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    let single = gpu
        .enqueue_grouped_q81_chain_sum(&x, &[(&bank, &one)])
        .unwrap();
    let plain = gpu.enqueue_grouped_q81(&x, &bank, &one).unwrap();
    let sum = gpu
        .enqueue_grouped_q81_chain_sum(&x, &[(&bank, &a), (&bank, &b)])
        .unwrap();
    gpu.finish().unwrap();
    assert_eq!(
        gpu.graph_stream().clone_dtoh(single.values()).unwrap(),
        gpu.graph_stream().clone_dtoh(plain.values()).unwrap()
    );
    let fused = gpu
        .enqueue_grouped_q81_chain_sum_fused(&x, &[(&bank, &a), (&bank, &b)])
        .unwrap();
    let ordered = gpu
        .enqueue_grouped_q81_chain_sum_ordered(&x, &[(&bank, &a), (&bank, &b)])
        .unwrap();
    gpu.finish().unwrap();
    let exact = gpu.graph_stream().clone_dtoh(ordered.values()).unwrap();
    assert_eq!(gpu.graph_stream().clone_dtoh(sum.values()).unwrap(), exact);
    let result = gpu.graph_stream().clone_dtoh(fused.values()).unwrap();
    assert_eq!(result.len(), 3 * 64);
    for (i, &v) in result.iter().enumerate() {
        let base = i / 64 * 4 * 64 + i % 64;
        let terms = std::array::from_fn::<_, 4, _>(|j| z[base + j * 64]);
        assert_eq!(exact[i], terms.iter().sum::<f32>());
        assert!(
            (v - exact[i]).abs() <= 4. * f32::EPSILON * terms.iter().map(|x| x.abs()).sum::<f32>()
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_workspace_reuses_storage_without_reusing_values() {
    let _context = CONTEXT.read().unwrap();
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let mut workspace = tensor_engine_cuda::GroupedWorkspace::default();
    let mut capacity = 0;
    let mut pending = Vec::new();
    for rows in [3, 7, 2, 1] {
        let data = values(rows * 64, rows as u32);
        let x = Runtime::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let ids = [0u32, 1].repeat(rows);
        let a = Runtime::upload(&mut gpu, BufferView::from_slice(&ids)).unwrap();
        let b = Runtime::upload(&mut gpu, BufferView::from_slice(&ids.repeat(2))).unwrap();
        let stages = [(&bank, &a), (&bank, &b), (&bank, &b)];
        let expected = gpu.enqueue_grouped_q81_chain_sum(&x, &stages).unwrap();
        let actual = gpu
            .enqueue_grouped_q81_chain_sum_with_workspace(&x, &stages, &mut workspace)
            .unwrap();
        let routes = tensor_engine_cuda::GroupLayout::new((rows * 4) as u32, 2).unwrap();
        capacity = capacity.max(rows * 4 * (64 * 4 + 2 * 36) + routes.words() * 4);
        assert_eq!(workspace.bytes(), capacity);
        pending.push((expected, actual));
    }
    gpu.finish().unwrap();
    for (expected, actual) in pending {
        assert_eq!(
            gpu.graph_stream().clone_dtoh(expected.values()).unwrap(),
            gpu.graph_stream().clone_dtoh(actual.values()).unwrap()
        );
    }
    let x = Runtime::upload(&mut gpu, BufferView::from_slice(&[1f32; 64])).unwrap();
    let bad = Runtime::upload(&mut gpu, BufferView::from_slice(&[2u32])).unwrap();
    gpu.enqueue_grouped_q81_chain_sum_borrowed(&x, &[(&bank, &bad), (&bank, &bad)], &mut workspace)
        .unwrap();
    assert_eq!(gpu.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
    // Exercise both reduction paths, changing IDs and activations between
    // calls and shrinking the result after a much larger allocation.
    for (rows, id) in [(1024, 0u32), (1024, 1), (2, 1), (2, 0)] {
        let data = values(rows * 64, 11 + id);
        let x = Runtime::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let ids = vec![id; rows * 2];
        let a = Runtime::upload(&mut gpu, BufferView::from_slice(&ids)).unwrap();
        let expected = gpu
            .enqueue_grouped_q81_chain_sum(&x, &[(&bank, &a)])
            .unwrap();
        let borrowed = gpu
            .enqueue_grouped_q81_chain_sum_borrowed(&x, &[(&bank, &a)], &mut workspace)
            .unwrap();
        gpu.finish().unwrap();
        assert_eq!(borrowed.values().len(), rows * 64);
        assert_eq!(
            gpu.graph_stream().clone_dtoh(expected.values()).unwrap(),
            gpu.graph_stream().clone_dtoh(borrowed.values()).unwrap()
        );
    }
    std::thread::spawn(move || drop(workspace)).join().unwrap();
    gpu.finish().unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_graph_replays_updated_input_and_routes() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let mut workspace = tensor_engine_cuda::GroupedWorkspace::default();
    for rows in [2, 1024] {
        let data = values(rows * 64, 9);
        let mut x = Runtime::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let a = vec![0u32; 2 * rows];
        let b = vec![1u32; 2 * rows];
        let mut ids = [
            Runtime::upload(&mut gpu, BufferView::from_slice(&a)).unwrap(),
            Runtime::upload(&mut gpu, BufferView::from_slice(&b)).unwrap(),
        ];
        let mut expected = Vec::new();
        for i in 0..2 {
            let result = gpu
                .enqueue_grouped_q81_chain_sum(&x, &[(&bank, &ids[i]), (&bank, &ids[1])])
                .unwrap();
            gpu.finish().unwrap();
            expected.push(gpu.graph_stream().clone_dtoh(result.values()).unwrap());
            assert_eq!(data.len(), expected.last().unwrap().len());
        }
        assert_ne!(expected[0], expected[1]);
        assert!(
            gpu.capture_grouped_q81_chain_sum(&mut x, &mut ids, &[(&bank, 2)], &mut workspace)
                .is_err()
        );
        let source = Runtime::upload(&mut gpu, BufferView::from_slice(&data)).unwrap();
        let mut g = gpu
            .capture_grouped_q81_chain_sum(
                &mut x,
                &mut ids,
                &[(&bank, 0), (&bank, 1)],
                &mut workspace,
            )
            .unwrap();
        assert!(g.set_input(&[0.]).is_err());
        assert!(g.set_ids(0, &[0]).is_err());
        assert!(g.set_ids(2, &a).is_err());
        g.set_input(&vec![0.; rows * 64]).unwrap();
        g.set_device_input(&source).unwrap();
        for (id, reference) in [&a, &b].into_iter().zip(expected) {
            g.set_ids(0, id).unwrap();
            let result = g.launch().unwrap().values();
            let actual = result.stream().clone_dtoh(result).unwrap();
            g.finish().unwrap();
            assert_eq!(actual, reference);
        }
        g.set_ids(1, &vec![2; 2 * rows]).unwrap();
        g.launch().unwrap();
        assert_eq!(g.finish().unwrap_err().code(), ErrorCode::IndexOutOfRange);
        g.set_ids(1, &b).unwrap();
        g.set_input(&vec![0.; rows * 64]).unwrap();
        let out = g.launch().unwrap().values();
        assert!(
            out.stream()
                .clone_dtoh(out)
                .unwrap()
                .iter()
                .all(|&v| v == 0.)
        );
        g.finish().unwrap();
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_graph_cache_keys_refresh_and_eviction() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_cuda::GroupedGraphCache;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 1)];
    assert!(GroupedGraphCache::new(&mut gpu, &plan, 0).is_err());
    let mut cache = GroupedGraphCache::new(&mut gpu, &plan, 2).unwrap();
    let x = values(64, 5);
    assert!(!cache.prepare(&x, &[&[0], &[1]]).unwrap());
    let one = cache.bytes();
    assert!(!cache.prepare(&x, &[&[0], &[0, 1]]).unwrap());
    assert!(cache.bytes() > one);
    assert!(cache.get(64, &[2, 1]).is_none());
    assert!(cache.get(128, &[1, 1]).is_none());
    {
        let mut graph = cache.get(64, &[1, 1]).unwrap();
        let out = graph.launch_or_reuse().unwrap().values();
        assert!(
            out.stream()
                .clone_dtoh(out)
                .unwrap()
                .iter()
                .any(|&v| v != 0.)
        );
        graph.finish().unwrap();
    }
    assert!(!cache.prepare(&values(128, 7), &[&[0, 1], &[0, 1]]).unwrap());
    assert!(cache.get(64, &[1, 2]).is_none());
    let held = cache.bytes();
    assert!(cache.prepare(&x, &[&[1], &[2]]).unwrap());
    {
        let mut graph = cache.get(64, &[1, 1]).unwrap();
        graph.launch_or_reuse().unwrap();
        assert_eq!(
            graph.finish().unwrap_err().code(),
            ErrorCode::IndexOutOfRange
        );
    }
    assert!(cache.prepare(&[0.; 64], &[&[1], &[0]]).unwrap());
    assert_eq!(cache.bytes(), held);
    let mut graph = cache.get(64, &[1, 1]).unwrap();
    let out = graph.launch_or_reuse().unwrap().values();
    assert!(
        out.stream()
            .clone_dtoh(out)
            .unwrap()
            .iter()
            .all(|&v| v == 0.)
    );
    graph.finish().unwrap();
    drop(graph);
    assert!(!cache.prepare(&x, &[&[0], &[0, 1]]).unwrap());
    assert!(cache.get(128, &[2, 2]).is_none());
    let mut graph = cache.get(64, &[1, 2]).unwrap();
    graph.set_input(&[0.; 64]).unwrap();
    let out = graph.launch_or_reuse().unwrap().values();
    assert!(
        out.stream()
            .clone_dtoh(out)
            .unwrap()
            .iter()
            .all(|&v| v == 0.)
    );
    graph.finish().unwrap();
    drop(graph);

    assert!(!cache.prepare(&x, &[&[1], &[1, 0, 1]]).unwrap());
    let mut graph = cache.get(64, &[1, 3]).unwrap();
    graph.set_ids(0, &[2]).unwrap();
    graph.launch_or_reuse().unwrap();
    assert_eq!(
        graph.finish().unwrap_err().code(),
        ErrorCode::IndexOutOfRange
    );
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_cache_shares_scratch_across_growth_and_recovers_from_failure() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_cuda::GroupedGraphCache;
    use tensor_engine_runtime::Device as Runtime;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 0)];
    let mut cache = GroupedGraphCache::new(&mut gpu, &plan, 3).unwrap();
    let mut saved = Vec::new();
    for rows in [3, 1024, 8] {
        let data = values(rows * 64, rows as u32);
        let ids = [0u32, 1].repeat(rows);
        let before = cache.bytes();
        assert!(!cache.prepare(&data, &[&ids]).unwrap());
        if rows == 8 {
            // The prior shape covers every scratch allocation. Only X,
            // one ID slot and the exact-size sum are new.
            assert_eq!(cache.bytes() - before, rows * (64 + 2 + 64) * 4);
        }
        let mut graph = cache.get(data.len(), &[ids.len()]).unwrap();
        let out = graph.launch().unwrap().values();
        saved.push((rows, out.stream().clone_dtoh(out).unwrap()));
        graph.finish().unwrap();
    }
    // Revisit old shapes after both growth and reuse, with no intervening
    // synchronization between the launches.
    for (rows, _) in &saved {
        cache.get(rows * 64, &[rows * 2]).unwrap().launch().unwrap();
    }
    for (rows, expected) in saved {
        let mut graph = cache.get(rows * 64, &[rows * 2]).unwrap();
        let out = graph.launch().unwrap().values();
        assert_eq!(out.stream().clone_dtoh(out).unwrap(), expected);
        graph.finish().unwrap();
    }
    let bad = vec![2u32; 2048];
    let x = values(2048 * 64, 7);
    assert_eq!(
        cache.prepare(&x, &[&bad]).unwrap_err().code(),
        ErrorCode::IndexOutOfRange
    );
    assert_eq!(cache.bytes(), 0);
    assert!(cache.get(8 * 64, &[16]).is_none());
    assert!(!cache.prepare(&x, &[&vec![0; 2048]]).unwrap());
    cache.get(x.len(), &[2048]).unwrap().launch().unwrap();
    drop(cache);
    gpu.finish().unwrap();
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_cache_reserves_each_scratch_maximum_before_capture() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_cuda::{GroupLayout, GroupedGraphCache};
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 1)];
    for (elements, lengths) in [
        (64, &[1][..]),
        (65, &[1, 2]),
        (64, &[2, 3]),
        (usize::MAX, &[1, 2]),
        (64, &[1, usize::MAX]),
    ] {
        assert!(
            GroupedGraphCache::with_shapes(&mut gpu, &plan, 2, &[(elements, lengths)]).is_err()
        );
    }
    // The ordered chain needs 4096 rows of F32 products. The larger
    // input uses fusion and needs only 2048 intermediate rows, but its
    // packed activations and route table require the largest allocations.
    let shapes: &[(usize, &[usize])] = &[(512 * 64, &[1024, 4096]), (1024 * 64, &[2048, 8192])];
    let mut cache = GroupedGraphCache::with_shapes(&mut gpu, &plan, 3, shapes).unwrap();
    let mut bytes = 4096 * 64 * 4 + 2048 * 2 * 36 + GroupLayout::new(8192, 2).unwrap().words() * 4;
    assert_eq!(cache.bytes(), bytes);
    for &(elements, slots) in shapes {
        assert!(cache.get(elements, slots).is_none());
        let ids = [vec![0; slots[0]], vec![1; slots[1]]];
        assert!(
            !cache
                .prepare(&values(elements, 3), &[&ids[0], &ids[1]])
                .unwrap()
        );
        bytes += (2 * elements + slots[0] + slots[1]) * 4;
        assert_eq!(cache.bytes(), bytes);
    }
    // A new shape beyond the hint must still grow and rebind safely.
    assert!(
        !cache
            .prepare(&values(2048 * 64, 7), &[&vec![0; 4096], &vec![1; 16384]])
            .unwrap()
    );
    for &(elements, slots) in shapes {
        let mut graph = cache.get(elements, slots).unwrap();
        let out = graph.launch().unwrap().values();
        assert_eq!(out.len(), elements);
        assert!(
            out.stream()
                .clone_dtoh(out)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        graph.finish().unwrap();
    }
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_cache_budget_boundary_eviction_and_rejection() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_cuda::GroupedGraphCache;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 0)];
    let shapes: &[(usize, &[usize])] = &[(64, &[2]), (128, &[4]), (64, &[2])];
    let scratch = GroupedGraphCache::with_shapes(&mut gpu, &plan, 2, shapes)
        .unwrap()
        .bytes();
    let small = (64 + 64 + 2) * 4;
    let limit = scratch + 3 * small;
    let x = values(64, 3);
    let y = values(128, 4);
    for budget in [limit, limit - 1] {
        let mut cache = GroupedGraphCache::with_budget(&mut gpu, &plan, 2, shapes, budget).unwrap();
        assert_eq!(cache.bytes(), if budget == limit { scratch } else { 0 });
        assert!(!cache.prepare(&x, &[&[0, 1]]).unwrap());
        assert!(!cache.prepare(&y, &[&[0, 1, 1, 0]]).unwrap());
        assert_eq!(cache.get(64, &[2]).is_some(), budget == limit);
        assert_eq!(
            cache.bytes(),
            if budget == limit {
                limit
            } else {
                limit - small
            }
        );
        assert_eq!(
            cache
                .prepare(&values(640, 7), &[&[0; 20]])
                .unwrap_err()
                .code(),
            ErrorCode::ResourceExhausted
        );
        let mut graph = cache.get(128, &[4]).unwrap();
        graph.launch().unwrap();
        graph.finish().unwrap();
    }
    let cache = GroupedGraphCache::with_budget(&mut gpu, &plan, 1, shapes, limit - small).unwrap();
    assert_eq!(cache.bytes(), scratch);
    drop(cache);
    // At equal frequency, keep the older graph with more warmup work.
    let mut cache = GroupedGraphCache::with_budget(&mut gpu, &plan, 3, shapes, limit).unwrap();
    cache.prepare(&y, &[&[0, 1, 1, 0]]).unwrap();
    cache.prepare(&x, &[&[0, 1]]).unwrap();
    cache.prepare(&x, &[&[0]]).unwrap();
    assert!(cache.get(128, &[4]).is_some());
    assert!(cache.get(64, &[2]).is_none());
    assert!(cache.get(64, &[1]).is_some());
    drop(cache);
    // Frequent use outweighs both rebuild cost and recency.
    let mut cache = GroupedGraphCache::with_budget(&mut gpu, &plan, 3, shapes, limit).unwrap();
    cache.prepare(&x, &[&[0, 1]]).unwrap();
    for _ in 0..4 {
        assert!(cache.get(64, &[2]).is_some());
    }
    cache.prepare(&y, &[&[0, 1, 1, 0]]).unwrap();
    cache.prepare(&x, &[&[0]]).unwrap();
    assert!(cache.get(128, &[4]).is_none());
    assert!(cache.get(64, &[2]).is_some());
    assert!(cache.get(64, &[1]).is_some());
    assert!(cache.bytes() <= limit);
    drop(cache);
    let mut cache = GroupedGraphCache::with_budget(&mut gpu, &plan, 2, shapes, 0).unwrap();
    assert_eq!(
        cache.prepare(&x, &[&[0, 1]]).unwrap_err().code(),
        ErrorCode::ResourceExhausted
    );
    assert_eq!(cache.bytes(), 0);
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_shared_io_prefixes_and_refresh() {
    let _context = CONTEXT.write().unwrap();
    use cudarc::driver::DeviceSlice;
    use tensor_engine_cuda::SharedGroupedGraphCache as Cache;
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 1)];
    let shapes: &[(usize, &[usize])] = &[(64, &[1, 2]), (128, &[2, 4]), (64, &[1, 2])];
    let bytes = Cache::new(&mut gpu, &plan, shapes, usize::MAX)
        .unwrap()
        .bytes();
    assert_eq!(
        Cache::new(&mut gpu, &plan, shapes, bytes - 1)
            .err()
            .unwrap()
            .code(),
        ErrorCode::ResourceExhausted
    );
    let mut cache = Cache::new(&mut gpu, &plan, shapes, bytes).unwrap();
    assert!(cache.run(64, &[1, 2]).is_err());
    let x = values(128, 4);
    cache.upload(&x, &[&[0, 1], &[1, 0, 0, 1]]).unwrap();
    assert!(cache.run(64, &[1, 1]).is_err());
    let mut first = Vec::new();
    for (i, rows) in [1, 2, 1, 2].into_iter().enumerate() {
        let (hit, out) = cache.run(rows * 64, &[rows, rows * 2]).unwrap();
        assert_eq!(hit, i >= 2);
        let data = out.stream().clone_dtoh(&out).unwrap();
        cache.finish().unwrap();
        assert_eq!(data.len(), rows * 64);
        assert_eq!(cache.bytes(), bytes);
        if i == 0 {
            first = data.clone();
            assert!(first.iter().any(|&v| v != 0.));
        }
        assert_eq!(first, &data[..64]);
    }
    cache.upload(&[0.; 64], &[&[0], &[0, 1]]).unwrap();
    assert!(cache.run(128, &[2, 4]).is_err());
    let (hit, out) = cache.run(64, &[1, 2]).unwrap();
    assert!(hit);
    assert!(
        out.stream()
            .clone_dtoh(&out)
            .unwrap()
            .iter()
            .all(|&v| v == 0.)
    );
    cache.finish().unwrap();
    cache.upload(&x, &[&[0, 1], &[0, 1, 2, 0]]).unwrap();
    cache.run(128, &[2, 4]).unwrap();
    assert_eq!(
        cache.finish().unwrap_err().code(),
        ErrorCode::IndexOutOfRange
    );
}

#[test]
#[ignore = "requires CUDA"]
fn grouped_pipeline_overlaps_fresh_batches_and_drains_errors() {
    let _context = CONTEXT.write().unwrap();
    use tensor_engine_cuda::{GroupedBatch, GroupedPipeline, SharedGroupedGraphCache};
    let mut gpu = Device::new().unwrap();
    let blocks = q8_weights(64, 2 * 64, 11);
    let bank = gpu
        .upload_grouped_q81(&TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [2, 64, 64]),
            data: BufferView::from_slice(&blocks),
            rows: 1,
            is_constant: true,
        })
        .unwrap();
    let plan = [(&bank, 0), (&bank, 1)];
    let shapes: &[(usize, &[usize])] = &[(64, &[1, 2]), (128, &[2, 4])];
    let min = SharedGroupedGraphCache::new(&mut gpu, &plan, shapes, usize::MAX)
        .unwrap()
        .bytes();
    let x = values(128, 7);
    let batches = [
        GroupedBatch {
            x: &x,
            ids: &[&[0, 1], &[1, 0, 0, 1]],
        },
        GroupedBatch {
            x: &[0.; 64],
            ids: &[&[0], &[1, 0]],
        },
        GroupedBatch {
            x: &x[..64],
            ids: &[&[1], &[0, 0]],
        },
        GroupedBatch {
            x: &[0.; 128],
            ids: &[&[1, 1], &[0, 0, 1, 1]],
        },
    ];
    let mut expected = None;
    for extra in [0, 67 * 4 - 1, 67 * 4, 131 * 4, 262 * 4 - 1, 262 * 4] {
        let mut pipe = GroupedPipeline::new(&mut gpu, &plan, shapes, min + extra).unwrap();
        let used = [0, 67 * 4, 131 * 4, 262 * 4]
            .into_iter()
            .filter(|&n| n <= extra)
            .max()
            .unwrap();
        assert_eq!(pipe.bytes(), min + used);
        assert!(pipe.run(&[]).unwrap().is_empty());
        let out = pipe.run(&batches).unwrap();
        assert!(out[0].iter().any(|&v| v != 0.));
        assert!(out[1].iter().all(|&v| v == 0.));
        assert_eq!(expected.get_or_insert(out.clone()), &out);
        let invalid = [
            GroupedBatch {
                x: &x,
                ids: &[&[0, 1], &[1, 0, 0, 2]],
            },
            GroupedBatch {
                x: &x[..64],
                ids: &[&[1], &[0, 1]],
            },
        ];
        assert_eq!(
            pipe.run(&invalid).unwrap_err().code(),
            ErrorCode::IndexOutOfRange
        );
        // Fail after the first download and the second upload are queued.
        // A subsequent run must never expose a previous or partial sum.
        let bad_shape = [
            GroupedBatch {
                x: &x,
                ids: &[&[0, 1], &[1, 0, 0, 1]],
            },
            GroupedBatch {
                x: &x[..64],
                ids: &[&[0], &[1, 0]],
            },
            GroupedBatch {
                x: &x[..32],
                ids: &[&[0], &[1, 0]],
            },
        ];
        assert_eq!(
            pipe.run(&bad_shape).unwrap_err().code(),
            ErrorCode::ShapeMismatch
        );
        assert_eq!(pipe.run(&batches[..1]).unwrap(), out[..1]);
        assert_eq!(pipe.run(&batches[..3]).unwrap(), out[..3]);
        assert_eq!(pipe.run(&batches).unwrap(), out);
    }
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn pipelined_tiles_keep_budget_and_reuse_turns() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Operation};
    let _guard = CONTEXT.read().unwrap();
    let mut device = Device::new().unwrap();
    let graph: tensor_engine_ir::Graph =
        "(graph (per_row x Float32) (shared w Float32) (output (matmul x w)))"
            .parse()
            .unwrap();
    for (m, k, n, budget) in [
        (7, 5, 11, 144),
        (17, 13, 23, 640),
        (11, 7, 5, 380),
        (3, 17, 41, 520),
        (9, 7, 15, 60),
        (31, 23, 19, 1536),
    ] {
        let types = [vec![k], vec![k, n]].map(|shape| TensorDescriptor::new(DType::Float32, shape));
        let resolved = graph.resolve(&types).unwrap();
        let mut model = CostModel::default();
        model.operation(Operation::MatMul, (1, k, 1), 10000, 100);
        model.upload(4, 1);
        model.upload(10000, 10000);
        model.download(4, 10);
        let mut session = DeviceSession::new(&mut device);
        session.set_matmul_tiling(true);
        session.set_cost_model(Some(std::sync::Arc::new(model)));
        session.set_profiling(true);
        for seed in [1, 5] {
            let data = [values(m * k, seed), values(k * n, seed + 1)];
            let inputs = std::array::from_fn::<_, 2, _>(|i| TensorBatch {
                descriptor: types[i].clone(),
                rows: m,
                is_constant: i == 1,
                data: BufferView::from_slice(&data[i]),
            });
            let mut reference = vec![0f32; m * n];
            let mut counters = None;
            for pipeline in [false, true] {
                session.set_tile_pipeline(pipeline);
                let mut result = vec![f32::NAN; m * n];
                let mut out = [TensorBatchOutput {
                    descriptor: resolved.output_descriptors()[0].clone(),
                    rows: m,
                    data: MutableBufferView::from_slice(&mut result),
                }];
                session
                    .execute(&resolved, &inputs, &[], &mut out, budget)
                    .unwrap();
                let profile = &session.profile()[0];
                assert!(profile.on_device);
                let peak = session.resources().peak_bytes;
                assert!(peak <= budget);
                let metrics = (profile.uploaded, profile.downloaded, peak);
                assert_eq!(*counters.get_or_insert(metrics), metrics);
                if pipeline {
                    for (a, b) in result.iter().zip(&reference) {
                        assert!((a - b).abs() < 1e-5 * b.abs().max(1.));
                    }
                } else {
                    reference = result;
                }
            }
        }
    }
}
