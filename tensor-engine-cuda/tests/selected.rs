//! Compare implicit Gather + MatMul with the checked CPU path on real hardware.
#![cfg(any(target_os = "linux", te_rocm))]

use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor,
};
use tensor_engine_cuda::Device;
use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::DeviceSession;

#[test]
#[ignore = "requires a CUDA GPU"]
fn selected_vectors_repeated_indices_and_budget_boundary() {
    let mut g = GraphBuilder::new();
    let mut input = |dtype, cardinality| {
        g.input(
            TensorType::new(dtype, ShapeConstraint::Unknown),
            cardinality,
        )
    };
    let x = input(DType::Float32, Cardinality::PerRow);
    let bank = input(DType::Float32, Cardinality::Shared);
    let ids = input(DType::UInt32, Cardinality::PerRow);
    let selected = g.gather(bank, ids, 0).unwrap();
    let product = g.matmul(x, selected).unwrap();
    let graph = g.finish([product]).unwrap();
    let mut device = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut device);
    session.set_profiling(true);
    let matrices: Vec<f32> = (0..4 * 11 * 35).map(|i| (i % 23) as f32 - 11.).collect();
    for choices in [1, 3] {
        let features: Vec<f32> = (0..2 * choices * 11).map(|i| (i % 7) as f32 - 3.).collect();
        let inputs = |indices| {
            [
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float32, [2, choices, 1, 11]),
                    rows: 1,
                    is_constant: false,
                    data: BufferView::from_slice(&features),
                },
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float32, [4, 11, 35]),
                    rows: 1,
                    is_constant: true,
                    data: BufferView::from_slice(&matrices),
                },
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::UInt32, [2, 3]),
                    rows: 1,
                    is_constant: false,
                    data: indices,
                },
            ]
        };
        let valid = [3u32, 0, 3, 1, 2, 0];
        let bad = [3u32, 0, 3, 1, 2, u32::MAX];
        let args = inputs(BufferView::from_slice(&valid));
        let resolved = graph
            .resolve(
                &args
                    .iter()
                    .map(|b| b.descriptor.clone())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        fn output(data: &mut [f32]) -> TensorBatchOutput<'_> {
            TensorBatchOutput {
                descriptor: TensorDescriptor::new(DType::Float32, [2, 3, 1, 35]),
                rows: 1,
                data: MutableBufferView::from_slice(data),
            }
        }
        let mut expected = vec![0f32; 6 * 35];
        tensor_engine_runtime::execute(&resolved, &args, &mut [output(&mut expected)]).unwrap();
        let size = args.iter().map(|b| b.data.byte_len()).sum::<usize>() + 4 * expected.len() + 4;
        let keys = [None, Some([7; 16])];
        session.clear();
        for (budget, gpu, hit) in [
            (size - 1, false, false),
            (size, true, false),
            (size, true, true),
        ] {
            let mut data = vec![f32::NAN; 6 * 35];
            session
                .execute(&resolved, &args, &keys, &mut [output(&mut data)], budget)
                .unwrap();
            assert_eq!(expected, data);
            let [event] = session.profile() else {
                panic!("expected one product")
            };
            assert_eq!(event.id, product);
            assert!(event.selected);
            assert_eq!(event.on_device, gpu);
            assert_eq!(
                event.uploaded,
                if gpu {
                    features.len() * 4 + 24 + if hit { 0 } else { matrices.len() * 4 }
                } else {
                    0
                }
            );
        }
        let err = session
            .execute(
                &resolved,
                &inputs(BufferView::from_slice(&bad)),
                &keys,
                &mut [output(&mut expected)],
                size,
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::IndexOutOfRange);
        assert_eq!(session.cached_bytes(), 0);
        assert!(session.profile().is_empty());
    }
}

#[cfg(not(te_rocm))]
#[test]
#[ignore = "requires a CUDA GPU"]
fn selected_columns_match_cpu_and_check_indices() {
    use tensor_engine_cuda::{Cones, Expressions};
    let mut g = GraphBuilder::new();
    let mut input = |dtype, cardinality| {
        g.input(
            TensorType::new(dtype, ShapeConstraint::Unknown),
            cardinality,
        )
    };
    let bank = input(DType::Float32, Cardinality::Shared);
    let ids = input(DType::UInt32, Cardinality::PerRow);
    let x = input(DType::Float32, Cardinality::PerRow);
    let selected = g.gather(bank, ids, 0).unwrap();
    let product = g.matmul(selected, x).unwrap();
    let graph = g.finish([product]).unwrap();
    let mut gpu = Device::new().unwrap();
    let cones = Cones::new(&graph);
    let weights: Vec<_> = (0..4 * 65 * 129).map(|i| (i % 7) as f32 - 3.).collect();
    for shape in [vec![129, 1], vec![1, 129, 1], vec![3, 129, 1]] {
        let x: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| (i % 11) as f32 - 5.)
            .collect();
        let mut session = DeviceSession::new(&mut gpu);
        session.set_fusion(Expressions::new(&cones));
        session.set_profiling(true);
        for indices in [[2, 0, 2u32], [2, u32::MAX, 1], [3, 3, 2]] {
            let inputs = [
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float32, [4, 65, 129]),
                    data: BufferView::from_slice(&weights),
                    rows: 1,
                    is_constant: true,
                },
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::UInt32, [3]),
                    data: BufferView::from_slice(&indices),
                    rows: 1,
                    is_constant: false,
                },
                TensorBatch {
                    descriptor: TensorDescriptor::new(DType::Float32, shape.clone()),
                    data: BufferView::from_slice(&x),
                    rows: 1,
                    is_constant: false,
                },
            ];
            let resolved = graph
                .resolve(&inputs.each_ref().map(|b| b.descriptor.clone()))
                .unwrap();
            fn output(y: &mut [f32]) -> TensorBatchOutput<'_> {
                TensorBatchOutput {
                    descriptor: TensorDescriptor::new(DType::Float32, [3, 65, 1]),
                    rows: 1,
                    data: MutableBufferView::from_slice(y),
                }
            }
            let mut result = vec![f32::NAN; 195];
            let status =
                session.execute(&resolved, &inputs, &[], &mut [output(&mut result)], 1 << 20);
            if indices.contains(&u32::MAX) {
                assert_eq!(status.unwrap_err().code(), ErrorCode::IndexOutOfRange);
                continue;
            }
            status.unwrap();
            let mut cpu = vec![0f32; 195];
            tensor_engine_runtime::execute(&resolved, &inputs, &mut [output(&mut cpu)]).unwrap();
            assert_eq!(cpu, result);
            let [step] = session.profile() else {
                panic!("gather was materialized")
            };
            assert!(step.on_device);
            assert_eq!(step.fused, Some("SelectedColumn"));
        }
    }
}
