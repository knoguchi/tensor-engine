//! A constant left matrix repeats even when a tile crosses a logical row.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BFloat16, BufferView, DType, Float16, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, infer_matmul,
};
use tensor_engine_metal::Device;

#[test]
fn mixed_storage_keeps_float32_accumulators() {
    let gpu = Device::new().unwrap();
    // The sum 2051 cannot be represented by either storage format.
    const K: usize = 2051;
    const ROWS: usize = 3;
    for (height, width) in [(1, 3), (7, 19)] {
        let x: Vec<_> = (0..height * K)
            .map(|i| Float16::from((1 + i / K) as f32))
            .collect();
        let w: Vec<_> = (0..K * width)
            .map(|i| BFloat16::from((1 + i % width) as f32))
            .collect();
        let lhs = TensorBatch {
            descriptor: TensorDescriptor::encoded(
                DType::Float32,
                tensor_engine_core::Encoding::Float16,
                [height, K],
            ),
            data: BufferView::from_slice(&x),
            rows: ROWS,
            is_constant: true,
        };
        let rhs = TensorBatch {
            descriptor: TensorDescriptor::encoded(
                DType::Float32,
                tensor_engine_core::Encoding::BFloat16,
                [K, width],
            ),
            data: BufferView::from_slice(&w),
            rows: ROWS,
            is_constant: true,
        };
        let descriptor = infer_matmul(&lhs.descriptor, &rhs.descriptor).unwrap();
        assert_eq!(descriptor.plain(), Some(DType::Float32));
        let matrix = gpu.upload(&rhs).unwrap();
        let mut values = vec![f32::NAN; ROWS * height * width];
        gpu.matmul(
            &lhs,
            &matrix,
            &mut TensorBatchOutput {
                descriptor,
                data: MutableBufferView::from_slice(&mut values),
                rows: ROWS,
            },
        )
        .unwrap();
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(v, (K * (1 + i / width % height) * (1 + i % width)) as f32);
        }
    }
}
