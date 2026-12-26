//! `dequantize` of Int8 and the top-k operators on the GPU, against the CPU.
//! Needs a CUDA GPU.

#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cpu::ops;
use tensor_engine_cuda::Device;

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn dequantize_matches_the_cpu() {
    let device = Device::new().unwrap();
    let shape = [3usize, 5];
    let values: Vec<i8> = (0..2 * 15)
        .map(|i| ((i * 37) % 255) as i8 / 2 - 60)
        .collect();
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Int8, shape),
        data: BufferView::from_slice(&values),
        rows: 2,
        is_constant: false,
    };
    let mut cpu = vec![0.0f32; 30];
    ops::dequantize(
        &input,
        &mut TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, shape),
            data: MutableBufferView::from_slice(&mut cpu),
            rows: 2,
        },
    )
    .unwrap();
    let mut gpu = vec![0.0f32; 30];
    device
        .dequantize(
            &input,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, shape),
                data: MutableBufferView::from_slice(&mut gpu),
                rows: 2,
            },
        )
        .unwrap();
    assert_eq!(gpu, cpu);
}

#[test]
#[ignore = "needs a CUDA GPU; run with cargo test -- --ignored"]
fn top_k_matches_the_cpu_with_ties_and_nan() {
    let device = Device::new().unwrap();
    // Two lines of 7 values, for one row: ties, a NaN, and equal values.
    let input_values: Vec<f32> = vec![
        1.0,
        5.0,
        3.0,
        5.0,
        -2.0,
        0.5,
        4.0, //
        f32::NAN,
        2.0,
        2.0,
        9.0,
        0.0,
        2.0,
        9.0,
    ];
    let rows = 1usize;
    let shape = [2usize, 7];
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(&input_values),
        rows,
        is_constant: false,
    };
    for k in [1usize, 3, 7] {
        let out_shape = [2usize, k];
        let mut cpu_values = vec![0.0f32; 2 * k];
        ops::top_k_values(
            &input,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, out_shape),
                data: MutableBufferView::from_slice(&mut cpu_values),
                rows,
            },
        )
        .unwrap();
        let mut gpu_values = vec![0.0f32; 2 * k];
        device
            .top_k_values(
                &input,
                &mut TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, out_shape),
                    data: MutableBufferView::from_slice(&mut gpu_values),
                    rows,
                },
            )
            .unwrap();
        // NaN is not equal to itself, so compare the bits.
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&gpu_values), bits(&cpu_values), "top_k_values k={k}");

        let mut cpu_indices = vec![0u32; 2 * k];
        ops::top_k_indices(
            &input,
            &mut TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::UInt32, out_shape),
                data: MutableBufferView::from_slice(&mut cpu_indices),
                rows,
            },
        )
        .unwrap();
        let mut gpu_indices = vec![0u32; 2 * k];
        device
            .top_k_indices(
                &input,
                &mut TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::UInt32, out_shape),
                    data: MutableBufferView::from_slice(&mut gpu_indices),
                    rows,
                },
            )
            .unwrap();
        assert_eq!(gpu_indices, cpu_indices, "top_k_indices k={k}");
    }
}
