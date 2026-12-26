//! `slice`, `transpose`, `concat` and `gather` on the GPU, against the CPU.
//! Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::Device;

fn operand<'a, T: Element>(
    dtype: DType,
    shape: &[usize],
    rows: usize,
    constant: bool,
    values: &'a [T],
) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(dtype, shape),
        data: BufferView::from_slice(values),
        rows,
        is_constant: constant,
    }
}

fn result<'a, T: Element>(
    dtype: DType,
    shape: &[usize],
    rows: usize,
    values: &'a mut [T],
) -> TensorBatchOutput<'a> {
    TensorBatchOutput {
        descriptor: TensorDescriptor::new(dtype, shape),
        data: MutableBufferView::from_slice(values),
        rows,
    }
}

/// Values of `dtype` for a test, from an index.
fn sample<T: Element>(count: usize, make: impl Fn(usize) -> T) -> Vec<T> {
    (0..count).map(make).collect()
}

fn check_all<T: Element + PartialEq + std::fmt::Debug>(
    device: &Device,
    dtype: DType,
    make: impl Fn(usize) -> T + Copy,
) {
    // slice: positions 1..3 of axis 1 of [2, 4, 3], with two rows.
    let shape = [2usize, 4, 3];
    let values = sample(2 * 2 * 4 * 3, make);
    let input = operand(dtype, &shape, 2, false, &values);
    let out_shape = [2usize, 2, 3];
    let mut cpu = vec![make(0); 2 * 12];
    ops::slice(&input, 1, 1, &mut result(dtype, &out_shape, 2, &mut cpu)).unwrap();
    let mut gpu = vec![make(0); 2 * 12];
    device
        .slice(&input, 1, 1, &mut result(dtype, &out_shape, 2, &mut gpu))
        .unwrap();
    assert_eq!(gpu, cpu, "slice {dtype:?}");

    // transpose: [2, 4, 3] with the permutation (2, 0, 1).
    let perm = [2usize, 0, 1];
    let t_shape = [3usize, 2, 4];
    let mut cpu = vec![make(0); 2 * 24];
    ops::transpose(&input, &perm, &mut result(dtype, &t_shape, 2, &mut cpu)).unwrap();
    let mut gpu = vec![make(0); 2 * 24];
    device
        .transpose(&input, &perm, &mut result(dtype, &t_shape, 2, &mut gpu))
        .unwrap();
    assert_eq!(gpu, cpu, "transpose {dtype:?}");

    // concat: [2, 4, 3] with a constant [2, 1, 3] along axis 1.
    let rhs_values = sample(6, |i| make(100 + i));
    let rhs = operand(dtype, &[2, 1, 3], 1, true, &rhs_values);
    let c_shape = [2usize, 5, 3];
    let mut cpu = vec![make(0); 2 * 30];
    ops::concat(&input, &rhs, 1, &mut result(dtype, &c_shape, 2, &mut cpu)).unwrap();
    let mut gpu = vec![make(0); 2 * 30];
    device
        .concat(&input, &rhs, 1, &mut result(dtype, &c_shape, 2, &mut gpu))
        .unwrap();
    assert_eq!(gpu, cpu, "concat {dtype:?}");

    // gather: rows 0 and 2 of axis 1 with two indices per row.
    let index_values: Vec<u32> = vec![2, 0, 3, 1];
    let indices = operand(DType::UInt32, &[2], 2, false, &index_values);
    let g_shape = [2usize, 2, 3];
    let mut cpu = vec![make(0); 2 * 2 * 3 * 2];
    ops::gather(
        &input,
        &indices,
        1,
        &mut result(dtype, &[2, 2, 3], 2, &mut cpu),
    )
    .unwrap();
    let mut gpu = vec![make(0); 2 * 2 * 3 * 2];
    device
        .gather(
            &input,
            &indices,
            1,
            &mut result(dtype, &g_shape, 2, &mut gpu),
        )
        .unwrap();
    assert_eq!(gpu, cpu, "gather {dtype:?}");
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn view_operators_match_the_cpu_for_float32() {
    let device = Device::new().unwrap();
    check_all::<f32>(&device, DType::Float32, |i| i as f32 * 0.5 - 3.0);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn view_operators_match_the_cpu_for_int8() {
    let device = Device::new().unwrap();
    check_all::<i8>(&device, DType::Int8, |i| (i as i64 * 37 % 251 - 125) as i8);
}
