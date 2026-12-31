#![cfg(target_os = "linux")]

use tensor_engine_core::{DType, ErrorCode, TensorDescriptor};
use tensor_engine_cuda::{Device, GraphBatch, GraphPipeline};
use tensor_engine_ir::{BinaryOp, Cardinality, Dim, GraphBuilder, ShapeConstraint, TensorType};

// Capturing on one stream can reject CUDA calls from another test in
// the same primary context. Give each pipeline its own capture window.
static CAPTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn ty() -> TensorType {
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    }
}

#[test]
#[ignore = "requires CUDA"]
fn pipeline_branch_reshape_and_multiple_outputs() {
    let _capture = CAPTURE.lock().unwrap();
    let mut gpu = Device::new().unwrap();
    let mut b = GraphBuilder::new();
    let a = b.input(ty(), Cardinality::PerRow);
    let bias = b.input(ty(), Cardinality::Shared);
    let x = b.input(ty(), Cardinality::PerRow);
    let sum = b.binary(BinaryOp::Add, a, bias).unwrap();
    let mul = b.binary(BinaryOp::Mul, x, sum).unwrap();
    let alias = b.reshape(mul, [Dim::Fixed(2), Dim::Fixed(2)]).unwrap();
    let reduced = b.reduce_sum(alias, 1).unwrap();
    let twice = b.binary(BinaryOp::Add, mul, mul).unwrap();
    let result = b.binary(BinaryOp::Add, twice, sum).unwrap();
    let probs = b.softmax(result).unwrap();
    let g = b.finish([reduced, result, probs]).unwrap();
    let d = TensorDescriptor::new(DType::Float32, [4]);
    let graph = g.resolve(&[d.clone(), d.clone(), d]).unwrap();
    let bias = [1., 2., 3., 4.];
    assert!(GraphPipeline::new(&mut gpu, &graph, &[], &[1], usize::MAX).is_err());
    assert!(GraphPipeline::new(&mut gpu, &graph, &[&bias], &[0], usize::MAX).is_err());
    let limit = GraphPipeline::new(&mut gpu, &graph, &[&bias], &[3], usize::MAX)
        .unwrap()
        .bytes();
    let io = 3 * (4 + 4 + 2 + 4 + 4) * 4;
    let min = limit - io;
    assert_eq!(
        GraphPipeline::new(&mut gpu, &graph, &[&bias], &[1, 3], min - 1)
            .err()
            .unwrap()
            .code(),
        ErrorCode::ResourceExhausted
    );
    for (budget, count) in [(min, 2), (min + io / 3, 3), (limit, 4)] {
        let mut pipe = GraphPipeline::new(&mut gpu, &graph, &[&bias], &[3, 1, 3], budget).unwrap();
        assert_eq!(pipe.bytes(), budget);
        assert_eq!(pipe.graph_count(), count);
        assert!(pipe.run(&[]).unwrap().is_empty());
        for rows in [1, 2] {
            assert!(
                pipe.run(&[GraphBatch {
                    rows,
                    inputs: &[&[1.], &bias]
                }])
                .is_err()
            );
        }
        for v in [1., 2., -1.] {
            let a = [v; 12];
            let x = [2.; 12];
            let batches = [
                GraphBatch {
                    rows: 3,
                    inputs: &[&a, &x],
                },
                GraphBatch {
                    rows: 1,
                    inputs: &[&bias, &bias],
                },
                GraphBatch {
                    rows: 3,
                    inputs: &[&a, &x],
                },
                GraphBatch {
                    rows: 3,
                    inputs: &[&x, &a],
                },
            ];
            let out = pipe.run(&batches).unwrap();
            for (row, batch) in out.iter().zip(&batches) {
                let sum: Vec<_> = batch.inputs[0]
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t + bias[i % 4])
                    .collect();
                let mul: Vec<_> = sum
                    .iter()
                    .zip(batch.inputs[1])
                    .map(|(a, b)| a * b)
                    .collect();
                assert_eq!(
                    row[0],
                    mul.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| v[0] + v[1])
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    row[1],
                    sum.iter()
                        .zip(mul)
                        .map(|(s, m)| s + 2. * m)
                        .collect::<Vec<_>>()
                );
                for p in row[2].as_chunks::<4>().0 {
                    assert!((p.iter().sum::<f32>() - 1.).abs() < 1e-5);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn pipeline_reuses_dead_storage_without_overwriting_aliases() {
    let _capture = CAPTURE.lock().unwrap();
    let mut gpu = Device::new().unwrap();
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let w = b.input(ty(), Cardinality::Shared);
    let y = b.matmul(x, w).unwrap();
    let double = b.binary(BinaryOp::Add, y, y).unwrap();
    let square = b.binary(BinaryOp::Mul, double, double).unwrap();
    let view = b.reshape(square, [Dim::Fixed(2)]).unwrap();
    let sum = b.binary(BinaryOp::Add, double, double).unwrap();
    let result = b.binary(BinaryOp::Add, view, sum).unwrap();
    let graph = b.finish([result]).unwrap();
    let resolved = graph
        .resolve(&[
            TensorDescriptor::new(DType::Float32, [2]),
            TensorDescriptor::new(DType::Float32, [2, 2]),
        ])
        .unwrap();
    let w = [1., 0., 0., 1.];
    // Three simultaneously live temporaries and two pairs of input/output buffers.
    let limit = 4 * (4 + 7 * 2 * 5);
    let mut pipe = GraphPipeline::new(&mut gpu, &resolved, &[&w], &[1, 5], limit).unwrap();
    assert_eq!(pipe.bytes(), limit);
    assert_eq!(pipe.graph_count(), 4);
    let batches = [
        GraphBatch {
            rows: 1,
            inputs: &[&[2., 3.]],
        },
        GraphBatch {
            rows: 5,
            inputs: &[&[1.; 10]],
        },
        GraphBatch {
            rows: 1,
            inputs: &[&[0., -1.]],
        },
    ];
    for _ in 0..3 {
        let result = pipe.run(&batches).unwrap();
        assert_eq!(
            result,
            vec![vec![vec![24., 48.]], vec![vec![8.; 10]], vec![vec![0., 0.]]]
        );
    }
    let mut out = pipe.run(&batches).unwrap();
    let ptr = out[0][0].as_ptr();
    pipe.run_into(&batches[2..], &mut out).unwrap();
    assert_eq!(out, vec![vec![vec![0., 0.]]]);
    assert_eq!(ptr, out[0][0].as_ptr());
    pipe.run_into(&[], &mut out).unwrap();
    assert!(out.is_empty());
}

#[test]
#[ignore = "requires CUDA"]
fn pipeline_materializes_slice_and_downloads_its_reshape() {
    let _capture = CAPTURE.lock().unwrap();
    let mut gpu = Device::new().unwrap();
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let slice = b.slice(x, 0, 1, 2).unwrap();
    let view = b.reshape(slice, [Dim::Fixed(1), Dim::Fixed(2)]).unwrap();
    let g = b.finish([view]).unwrap();
    let graph = g
        .resolve(&[TensorDescriptor::new(DType::Float32, [4])])
        .unwrap();
    let mut pipe = GraphPipeline::new(&mut gpu, &graph, &[], &[1], 24).unwrap();
    let result = pipe
        .run(&[GraphBatch {
            rows: 1,
            inputs: &[&[0., 3., 4., 5.]],
        }])
        .unwrap();
    assert_eq!(result, vec![vec![vec![3., 4.]]]);
}

#[test]
#[ignore = "requires CUDA"]
fn smaller_slice_reuses_persistent_scratch_across_graphs() {
    let _capture = CAPTURE.lock().unwrap();
    let mut gpu = Device::new().unwrap();
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let a = b.binary(BinaryOp::Add, x, x).unwrap();
    let twice = b.binary(BinaryOp::Add, a, a).unwrap();
    let slice = b.slice(twice, 0, 1, 2).unwrap();
    let out = b.binary(BinaryOp::Add, slice, slice).unwrap();
    let g = b.finish([out]).unwrap();
    let graph = g
        .resolve(&[TensorDescriptor::new(DType::Float32, [4])])
        .unwrap();
    // Two 48-byte temporaries and four rows of 24-byte I/O. A separate
    // slice allocation would force the smaller I/O lane out of budget.
    let mut pipe = GraphPipeline::new(&mut gpu, &graph, &[], &[1, 3], 192).unwrap();
    for v in [1., -1., 2.] {
        let x = [0., v, 2., 0., 0., 3., 4., 0., 0., 5., 6., 0.];
        let batches = [
            GraphBatch {
                rows: 3,
                inputs: &[&x],
            },
            GraphBatch {
                rows: 1,
                inputs: &[&x[..4]],
            },
        ];
        let result = pipe.run(&batches).unwrap();
        assert_eq!(
            result,
            vec![
                vec![vec![8. * v, 16., 24., 32., 40., 48.]],
                vec![vec![8. * v, 16.]]
            ]
        );
        assert_eq!((pipe.bytes(), pipe.graph_count()), (192, 3));
    }
}

#[test]
#[ignore = "requires CUDA"]
fn double_replay_preserves_low_bits_and_uses_byte_budgets() {
    let _capture = CAPTURE.lock().unwrap();
    let mut gpu = Device::new().unwrap();
    let g:tensor_engine_ir::Graph="(graph (per_row x Float64) (shared w Float64) (output (add (matmul x w) 0.0000000000000002220446049250313)))".parse().unwrap();
    let graph = g
        .resolve(&[
            TensorDescriptor::new(DType::Float64, [2]),
            TensorDescriptor::new(DType::Float64, [2, 2]),
        ])
        .unwrap();
    let weights = [1., 0., 0., 1.];
    assert!(GraphPipeline::new(&mut gpu, &graph, &[&[0.; 8]], &[1], usize::MAX).is_err());
    let mut pipeline =
        GraphPipeline::new_f64(&mut gpu, &graph, &[&weights], &[1, 3], usize::MAX).unwrap();
    assert_eq!(pipeline.pinned_bytes(), 3 * 2 * 8 * 3);
    let one = GraphBatch {
        rows: 1,
        inputs: &[&[1., -1.]],
    };
    let three = GraphBatch {
        rows: 3,
        inputs: &[&[1., 2., 3., 4., 5., 6.]],
    };
    let out = pipeline.run(&[one, three]).unwrap();
    assert_eq!(out[0][0], [1. + f64::EPSILON, -1. + f64::EPSILON]);
    assert_eq!(out[1][0], [1. + f64::EPSILON, 2., 3., 4., 5., 6.]);
}
