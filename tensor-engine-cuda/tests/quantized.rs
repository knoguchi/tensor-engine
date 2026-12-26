//! Batched products with `Int8` and `Q8_0` right operands on the GPU, against
//! the CPU. Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::Device;

/// The largest relative error between the GPU and the CPU, which round the
/// products in the same integers and differ only in the sums of the scales.
const TOLERANCE: f32 = 1e-4;

fn lhs_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 11) % 23) as f32 * 0.1 - 1.1)
        .collect()
}

fn compare(gpu: &[f32], cpu: &[f32], what: &str) {
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        let error = (g - c).abs() / c.abs().max(1.0);
        assert!(error <= TOLERANCE, "{what} element {i}: gpu {g}, cpu {c}");
    }
}

fn run_both(
    device: &Device,
    lhs: &TensorBatch<'_>,
    rhs: &TensorBatch<'_>,
    out_shape: &[usize],
    rows: usize,
) -> (Vec<f32>, Vec<f32>) {
    let out_len = out_shape.iter().product::<usize>() * rows;
    let mut cpu = vec![0.0f32; out_len];
    ops::matmul_nd(
        lhs,
        rhs,
        None,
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
            lhs,
            rhs,
            None,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, out_shape),
                data: MutableBufferView::from_slice(&mut gpu),
                rows,
            },
        )
        .unwrap();
    (gpu, cpu)
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn int8_right_operand_matches_the_cpu() {
    let device = Device::new().unwrap();
    // 40 is not a multiple of 32, so the last group of a row is partial.
    let (n, m, rows) = (40usize, 6usize, 2usize);
    let lhs_data = lhs_values(2 * 3 * n * rows);
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2usize, 3, n]),
        data: BufferView::from_slice(&lhs_data),
        rows,
        is_constant: false,
    };
    let weights: Vec<i8> = (0..n * m)
        .map(|i| (((i * 29) % 255) as i32 - 127) as i8)
        .collect();
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int8, [n, m]),
        data: BufferView::from_slice(&weights),
        rows: 1,
        is_constant: true,
    };
    let (gpu, cpu) = run_both(&device, &lhs, &rhs, &[2, 3, m], rows);
    compare(&gpu, &cpu, "int8 right operand");
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn q8_right_operand_matches_the_cpu() {
    let device = Device::new().unwrap();
    // Q8_0 needs rows of 32 values: [64, 5] is 2 blocks per column.
    let (n, m, rows) = (64usize, 5usize, 1usize);
    let lhs_data = lhs_values(4 * n);
    let lhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [4usize, n]),
        data: BufferView::from_slice(&lhs_data),
        rows,
        is_constant: false,
    };
    // Columns of blocks: m columns, each with n / 32 blocks.
    let blocks_per_column = n / 32;
    let mut blocks = Vec::new();
    for column in 0..m {
        for block in 0..blocks_per_column {
            let mut values = [0i8; 32];
            for (i, value) in values.iter_mut().enumerate() {
                *value = (((column * 31 + block * 7 + i * 5) % 200) as i32 - 100) as i8;
            }
            // 0x3C00 is 1.0 in half precision, little-endian.
            blocks.push(Q8Block {
                scale: [0x00, 0x3C],
                values,
            });
        }
    }
    let rhs = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Q8_0, [n, m]),
        data: BufferView::from_slice(&blocks),
        rows: 1,
        is_constant: true,
    };
    let (gpu, cpu) = run_both(&device, &lhs, &rhs, &[4, m], rows);
    compare(&gpu, &cpu, "q8 right operand");
}

/// Q8_0 blocks of `matrices` matrices of `n` by `m`, stored as runs of blocks
/// per column, as `ops::dequantize` reads them.
fn q8_matrices(matrices: usize, n: usize, m: usize) -> Vec<Q8Block> {
    let blocks_per_column = n / 32;
    let mut blocks = Vec::new();
    for matrix in 0..matrices {
        for column in 0..m {
            for block in 0..blocks_per_column {
                let mut values = [0i8; 32];
                for (i, value) in values.iter_mut().enumerate() {
                    *value = (((matrix * 53 + column * 31 + block * 7 + i * 5) % 200) as i32 - 100)
                        as i8;
                }
                blocks.push(Q8Block {
                    scale: [0x00, 0x3C],
                    values,
                });
            }
        }
    }
    blocks
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn q8_dequantize_matches_the_cpu() {
    let device = Device::new().unwrap();
    let (matrices, n, m) = (2usize, 64usize, 5usize);
    let blocks = q8_matrices(matrices, n, m);
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Q8_0, [matrices, n, m]),
        data: BufferView::from_slice(&blocks),
        rows: 1,
        is_constant: true,
    };
    let out_len = matrices * n * m;
    let mut cpu = vec![0.0f32; out_len];
    ops::dequantize(
        &input,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [matrices, n, m]),
            data: MutableBufferView::from_slice(&mut cpu),
            rows: 1,
        },
    )
    .unwrap();
    let mut gpu = vec![0.0f32; out_len];
    device
        .dequantize(
            &input,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [matrices, n, m]),
                data: MutableBufferView::from_slice(&mut gpu),
                rows: 1,
            },
        )
        .unwrap();
    assert_eq!(gpu, cpu);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn q8_gather_matches_the_cpu() {
    let device = Device::new().unwrap();
    // A column of an embedding table: gather columns of a [64, 5] matrix.
    let (n, m) = (64usize, 5usize);
    let blocks = q8_matrices(1, n, m);
    let matrix = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Q8_0, [n, m]),
        data: BufferView::from_slice(&blocks),
        rows: 1,
        is_constant: true,
    };
    let index_values: Vec<u32> = vec![3, 0, 4];
    let indices = TensorBatch {
        descriptor: TensorDescriptor::new(DType::UInt32, [3usize]),
        data: BufferView::from_slice(&index_values),
        rows: 1,
        is_constant: true,
    };
    let out_shape = [n, 3usize];
    let blocks_out = n / 32 * 3;
    let mut cpu = vec![
        Q8Block {
            scale: [0; 2],
            values: [0; 32]
        };
        blocks_out
    ];
    ops::gather(
        &matrix,
        &indices,
        1,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Q8_0, out_shape),
            data: MutableBufferView::from_slice(&mut cpu),
            rows: 1,
        },
    )
    .unwrap();
    let mut gpu = vec![
        Q8Block {
            scale: [0; 2],
            values: [0; 32]
        };
        blocks_out
    ];
    device
        .gather(
            &matrix,
            &indices,
            1,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Q8_0, out_shape),
                data: MutableBufferView::from_slice(&mut gpu),
                rows: 1,
            },
        )
        .unwrap();
    assert!(
        gpu.iter()
            .zip(&cpu)
            .all(|(g, c)| g.scale == c.scale && g.values == c.values)
    );

    // Whole matrices of a [3, 64, 5] tensor, selected along the first axis.
    let experts = q8_matrices(3, n, m);
    let tensor = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Q8_0, [3usize, n, m]),
        data: BufferView::from_slice(&experts),
        rows: 1,
        is_constant: true,
    };
    let picks: Vec<u32> = vec![2, 0];
    let picks = TensorBatch {
        descriptor: TensorDescriptor::new(DType::UInt32, [2usize]),
        data: BufferView::from_slice(&picks),
        rows: 1,
        is_constant: true,
    };
    let blocks_out = 2 * n * m / 32;
    let mut cpu = vec![
        Q8Block {
            scale: [0; 2],
            values: [0; 32]
        };
        blocks_out
    ];
    ops::gather(
        &tensor,
        &picks,
        0,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Q8_0, [2usize, n, m]),
            data: MutableBufferView::from_slice(&mut cpu),
            rows: 1,
        },
    )
    .unwrap();
    let mut gpu = vec![
        Q8Block {
            scale: [0; 2],
            values: [0; 32]
        };
        blocks_out
    ];
    device
        .gather(
            &tensor,
            &picks,
            0,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Q8_0, [2usize, n, m]),
                data: MutableBufferView::from_slice(&mut gpu),
                rows: 1,
            },
        )
        .unwrap();
    assert!(
        gpu.iter()
            .zip(&cpu)
            .all(|(g, c)| g.scale == c.scale && g.values == c.values)
    );
}
