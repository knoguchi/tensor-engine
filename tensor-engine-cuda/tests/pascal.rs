#![cfg(all(target_os = "linux", not(te_rocm)))]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::PascalDevice;
use tensor_engine_ir::{BinaryOp, Cardinality, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::{Device, DeviceSession};

#[test]
#[ignore = "requires a CUDA driver and SM 6.1 or later"]
fn strict_pascal_execution_checks_tail_rows_and_rejects_unsupported_ops() {
    let mut gpu = PascalDevice::new().unwrap();
    let rows = 3;
    let x: Vec<f32> = (0..rows * 23 * 2).map(|i| i as f32).collect();
    let y = vec![1f32; x.len()];
    let w = [1f32, 0., 2., 0., 1., -1.];
    let input = |shape, values, shared| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(values),
        rows,
        is_constant: shared,
    };
    let inputs = [
        input([23, 2], &x, false),
        input([23, 2], &y, false),
        input([2, 3], &w, true),
    ];
    let types = inputs.each_ref().map(|b| b.descriptor.clone());
    for op in [BinaryOp::Add, BinaryOp::Sub] {
        let mut builder = GraphBuilder::new();
        let ty = || TensorType::new(DType::Float32, ShapeConstraint::Unknown);
        let a = builder.input(ty(), Cardinality::PerRow);
        let b = builder.input(ty(), Cardinality::PerRow);
        let c = builder.input(ty(), Cardinality::Shared);
        let sum = builder.binary(op, a, b).unwrap();
        let product = builder.matmul(sum, c).unwrap();
        let graph = builder.finish([product]).unwrap();
        let resolved = graph.resolve(&types).unwrap();
        let mut session = DeviceSession::new(&mut gpu);
        let mut plan = session
            .prepare_backend(&resolved, &inputs, rows, 1 << 20)
            .unwrap();
        if op == BinaryOp::Sub {
            assert!(plan.require_device().is_err());
            continue;
        }
        let mut values = vec![0f32; rows * 23 * 3];
        plan.execute(
            &inputs,
            &mut [TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [23, 3]),
                data: MutableBufferView::from_slice(&mut values),
                rows,
            }],
            true,
        )
        .unwrap();
        for (pair, out) in x.as_chunks::<2>().0.iter().zip(values.as_chunks::<3>().0) {
            let (a, b) = (pair[0] + 1., pair[1] + 1.);
            assert_eq!(*out, [a, b, 2. * a - b]);
        }
    }
    assert_eq!(gpu.last_kernel(), Some("pascal_matmul"));
}
