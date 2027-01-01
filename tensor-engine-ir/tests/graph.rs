use tensor_engine_core::{DType, Encoding, ErrorCode, TensorDescriptor};
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, Node, ShapeConstraint, TensorType};

use Cardinality::{PerRow, Shared};
use DType::{Float32, Float64};

fn ty(dtype: DType, shape: Option<&[usize]>) -> TensorType {
    TensorType::new(
        dtype,
        match shape {
            Some(shape) => ShapeConstraint::Fixed(shape.to_vec()),
            None => ShapeConstraint::Unknown,
        },
    )
}

fn single_matmul(lhs: TensorType, rhs: TensorType) -> Result<Graph, ErrorCode> {
    let mut builder = GraphBuilder::new();
    let lhs = builder.input(lhs, PerRow);
    let rhs = builder.input(rhs, Shared);
    let output = builder.matmul(lhs, rhs).map_err(|e| e.code())?;
    builder.finish([output]).map_err(|e| e.code())
}

#[test]
fn static_validation_table() {
    type Shape = Option<&'static [usize]>;
    let cases: &[(Shape, Shape, Result<Shape, ErrorCode>)] = &[
        (Some(&[4]), Some(&[4, 3]), Ok(Some(&[3]))),
        (Some(&[2, 4]), Some(&[4, 3]), Ok(Some(&[2, 3]))),
        (Some(&[5]), Some(&[4, 3]), Err(ErrorCode::ShapeMismatch)),
        (Some(&[4]), Some(&[4]), Err(ErrorCode::UnsupportedRank)),
        (Some(&[4]), None, Ok(None)),
        (Some(&[2, 4]), None, Ok(None)),
        (Some(&[]), None, Err(ErrorCode::UnsupportedRank)),
        (Some(&[1, 2, 4]), None, Ok(None)),
        (None, Some(&[4, 3]), Ok(None)),
        (None, Some(&[4]), Err(ErrorCode::UnsupportedRank)),
        (None, Some(&[1, 4, 3]), Ok(None)),
        (
            Some(&[5, 1, 2, 4]),
            Some(&[6, 4, 3]),
            Ok(Some(&[5, 6, 2, 3])),
        ),
        (Some(&[5, 2, 4]), Some(&[4, 3]), Ok(Some(&[5, 2, 3]))),
        (
            Some(&[5, 2, 4]),
            Some(&[6, 4, 3]),
            Err(ErrorCode::ShapeMismatch),
        ),
        (
            Some(&[4]),
            Some(&[6, 4, 3]),
            Err(ErrorCode::UnsupportedRank),
        ),
        (None, None, Ok(None)),
    ];
    for dtype in [Float32, Float64] {
        for (lhs, rhs, expected) in cases {
            let actual = single_matmul(ty(dtype, *lhs), ty(dtype, *rhs))
                .map(|graph| graph.value_type(graph.outputs()[0]).clone());
            assert_eq!(
                actual,
                expected.map(|shape| ty(dtype, shape)),
                "{lhs:?} x {rhs:?}"
            );
        }
    }
}

#[test]
fn dtype_is_checked_first_even_without_shapes() {
    for (lhs, rhs) in [
        (None, None),
        (None, Some(&[4][..])),
        (Some(&[][..]), None),
        (Some(&[5][..]), Some(&[4, 3][..])),
    ] {
        for (l, r) in [(Float32, Float64), (Float64, Float32)] {
            let error = single_matmul(ty(l, lhs), ty(r, rhs)).unwrap_err();
            assert_eq!(error, ErrorCode::DTypeMismatch);
        }
    }
}

#[test]
fn only_two_shared_operands_give_a_shared_result() {
    for (l, r, expected) in [
        (PerRow, PerRow, PerRow),
        (PerRow, Shared, PerRow),
        (Shared, PerRow, PerRow),
        (Shared, Shared, Shared),
    ] {
        let mut builder = GraphBuilder::new();
        let lhs = builder.input(ty(Float32, None), l);
        let rhs = builder.input(ty(Float32, None), r);
        let output = builder.matmul(lhs, rhs).unwrap();
        let graph = builder.finish([output]).unwrap();
        assert_eq!(graph.cardinality(output), expected);
        assert_eq!(graph.inputs(), [lhs, rhs]);
        assert_eq!(*graph.node(output), Node::MatMul { lhs, rhs });
    }
}

#[test]
fn invalid_graphs_are_rejected() {
    let mut builder = GraphBuilder::new();
    let input = builder.input(ty(Float32, None), PerRow);
    let foreign = builder.matmul(input, input).unwrap();

    let mut other = GraphBuilder::new();
    let known = other.input(ty(Float32, None), PerRow);
    for (lhs, rhs) in [(known, foreign), (foreign, known)] {
        let error = other.matmul(lhs, rhs).unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidGraph);
    }
    let error = other.finish([foreign]).unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidGraph);

    let error = builder.finish([input]).unwrap_err();
    assert_eq!(error.code(), ErrorCode::InvalidGraph);
}

#[test]
fn resolve_checks_inputs_and_infers_the_output() {
    let shape = |shape: &[usize]| TensorDescriptor::new(Float32, shape);
    let graph = single_matmul(ty(Float32, None), ty(Float32, Some(&[4, 3]))).unwrap();
    let output = |inputs: &[TensorDescriptor]| {
        graph
            .resolve(inputs)
            .map(|resolved| resolved.output_descriptors()[0].clone())
            .map_err(|e| e.code())
    };
    assert_eq!(output(&[shape(&[4]), shape(&[4, 3])]), Ok(shape(&[3])));
    assert_eq!(
        output(&[shape(&[2, 4]), shape(&[4, 3])]),
        Ok(shape(&[2, 3]))
    );

    let mismatch = Err(ErrorCode::InputMismatch);
    assert_eq!(output(&[shape(&[4])]), mismatch);
    assert_eq!(
        output(&[shape(&[4]), shape(&[4, 3]), shape(&[4])]),
        mismatch
    );
    assert_eq!(output(&[shape(&[4]), shape(&[4, 5])]), mismatch);
    let wrong_dtype = TensorDescriptor::new(Float64, [4]);
    assert_eq!(output(&[wrong_dtype, shape(&[4, 3])]), mismatch);

    // Unknown shapes that turn out to be wrong are operator errors.
    assert_eq!(
        output(&[shape(&[5]), shape(&[4, 3])]),
        Err(ErrorCode::ShapeMismatch)
    );
    assert_eq!(
        output(&[shape(&[]), shape(&[4, 3])]),
        Err(ErrorCode::UnsupportedRank)
    );
}

#[test]
fn q8_columns_need_whole_blocks_at_build_and_resolution() {
    let q8 = |shape: Option<&[usize]>| TensorType {
        encoding: Encoding::Q8_0,
        ..ty(Float32, shape)
    };
    let err = single_matmul(ty(Float32, None), q8(Some(&[31, 2]))).unwrap_err();
    assert_eq!(err, ErrorCode::ShapeMismatch);
    let graph = single_matmul(ty(Float32, None), q8(None)).unwrap();
    let resolve = |n| {
        graph.resolve(&[
            TensorDescriptor::new(Float32, [n]),
            TensorDescriptor::encoded(Float32, Encoding::Q8_0, [n, 2]),
        ])
    };
    // A plain matrix is another type.
    let plain = [[32].as_slice(), &[32, 2]].map(|shape| TensorDescriptor::new(Float32, shape));
    assert_eq!(
        graph.resolve(&plain).unwrap_err().code(),
        ErrorCode::InputMismatch
    );
    assert_eq!(resolve(31).unwrap_err().code(), ErrorCode::ShapeMismatch);
    assert_eq!(resolve(32).unwrap().output_descriptors()[0].shape, [2]);
}

#[test]
fn dynamic_left_operand_accepts_a_batch_of_matrices() {
    let graph = single_matmul(ty(Float32, None), ty(Float32, Some(&[2, 3, 4]))).unwrap();
    let resolved = graph
        .resolve(&[
            TensorDescriptor::new(Float32, [2, 1, 3]),
            TensorDescriptor::new(Float32, [2, 3, 4]),
        ])
        .unwrap();
    assert_eq!(resolved.output_descriptors()[0].shape, [2, 1, 4]);
}

#[test]
fn balanced_concat_preserves_odd_input_order_and_bounds_depth() {
    use tensor_engine_ir::ValueId;
    fn visit(g: &Graph, id: ValueId, order: &mut Vec<usize>) -> usize {
        match *g.node(id) {
            Node::Input { index } => {
                order.push(index);
                0
            }
            Node::Concat { lhs, rhs, axis: 1 } => {
                1 + visit(g, lhs, order).max(visit(g, rhs, order))
            }
            _ => panic!("unexpected operator"),
        }
    }
    let mut b = GraphBuilder::new();
    let inputs: Vec<_> = (1..=17)
        .map(|i| b.input(ty(Float32, Some(&[2, i])), PerRow))
        .collect();
    assert!(b.concat_many(&[], 1).is_err());
    assert_eq!(b.concat_many(&inputs[..1], 1).unwrap(), inputs[0]);
    let out = b.concat_many(&inputs, 1).unwrap();
    let graph = b.finish([out]).unwrap();
    let mut order = Vec::new();
    assert_eq!(visit(&graph, out, &mut order), 5);
    assert_eq!(order, (0..17).collect::<Vec<_>>());
}
