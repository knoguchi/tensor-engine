use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, Program, ShapeConstraint, TensorType};

#[test]
fn both_forms_round_trip_with_three_operands() {
    let mut b = GraphBuilder::new();
    let f = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
    let x = b.input(f.clone(), Cardinality::Shared);
    let i = b.input(
        TensorType::new(DType::UInt32, ShapeConstraint::Unknown),
        Cardinality::Shared,
    );
    let u = b.input(f, Cardinality::PerRow);
    let a = b.scatter(x, i, u, 1).unwrap();
    let s = b.scatter_add(x, i, u, 1).unwrap();
    let g = b.finish([a, s]).unwrap();
    assert_eq!(g.node(a).operands().collect::<Vec<_>>(), [x, i, u]);
    assert_eq!(g.cardinality(s), Cardinality::PerRow);
    let text = g.to_string();
    assert!(text.contains("(scatter ") && text.contains("(scatter_add "));
    let g: Graph = text.parse().unwrap();
    assert_eq!(text, g.to_string());
    let x = TensorDescriptor::new(DType::Float32, [2, 3, 4]);
    let i = TensorDescriptor::new(DType::UInt32, [5]);
    let u = TensorDescriptor::new(DType::Float32, [2, 5, 4]);
    assert_eq!(
        g.resolve(&[x.clone(), i.clone(), u])
            .unwrap()
            .output_descriptors(),
        &[x.clone(), x.clone()]
    );
    assert!(
        g.resolve(&[x, i, TensorDescriptor::new(DType::Float32, [2, 3, 4])])
            .is_err()
    );
}

#[test]
fn check_rank_axis_and_slice_extents() {
    let p: Program = "(graph (per_row x Float32) (shared i UInt32) (per_row u Float32)
        (output (scatter_add x i u 1)))"
        .parse()
        .unwrap();
    let mut inputs = [
        vec![None, Some(3), Some(4)],
        vec![Some(5)],
        vec![Some(2), Some(5), None],
    ];
    assert_eq!(
        p.output_shapes(&inputs).unwrap(),
        [vec![Some(2), Some(3), Some(4)]]
    );
    for invalid in [
        vec![Some(2), Some(4), None],
        vec![None, Some(5), Some(3)],
        vec![None, Some(5)],
    ] {
        inputs[2] = invalid;
        assert!(p.output_shapes(&inputs).is_err());
    }
    for (x, i, u, axis) in [
        ("(2 3)", "(5)", "(2 5)", 2),
        ("(2 3)", "(1 5)", "(2 5)", 1),
        ("(2 3)", "(0)", "(2 0)", 1),
        ("(2 0)", "(5)", "(2 5)", 1),
        ("", "(5)", "(2 3)", 1),
        ("(2 3)", "", "(3 5)", 1),
        ("(2 3)", "(5)", "", 2),
    ] {
        let text = format!(
            "(graph (per_row x Float32 {x}) (shared i UInt32 {i}) (per_row u Float32 {u}) (output (scatter x i u {axis})))"
        );
        assert!(text.parse::<Graph>().is_err(), "{text}");
    }
}
