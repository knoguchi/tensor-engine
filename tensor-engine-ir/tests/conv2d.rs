use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{
    Cardinality, Conv2d, Graph, GraphBuilder, Program, ShapeConstraint, TensorType,
};

fn shape(dims: &[usize]) -> TensorDescriptor {
    TensorDescriptor::new(DType::Float32, dims.to_vec())
}

#[test]
fn builder_and_text_agree_on_default_chw() {
    let mut b = GraphBuilder::new();
    let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
    let x = b.input(ty.clone(), Cardinality::PerRow);
    let w = b.input(ty, Cardinality::Shared);
    let y = b.conv2d(x, w, Conv2d::default()).unwrap();
    let g = b.finish([y]).unwrap();
    let text = "(graph (per_row x Float32) (shared w Float32) (output (conv2d x w)))";
    assert_eq!(g.to_string(), text.parse::<Graph>().unwrap().to_string());
    assert_eq!(
        g.resolve(&[shape(&[3, 8, 9]), shape(&[5, 3, 2, 4])])
            .unwrap()
            .output_descriptors(),
        &[shape(&[5, 7, 6])]
    );
}

#[test]
fn grouped_nchw_preserves_partial_dimensions_and_round_trips() {
    let p: Program = "(graph (per_row x Float32) (shared w Float32 (6 2 3 2))
        (output (conv2d x w 1 2 0 1 2 3 2 1 2)))"
        .parse()
        .unwrap();
    let w = vec![None; 4];
    let result = p
        .output_shapes(&[vec![Some(7), Some(4), None, Some(11)], w.clone()])
        .unwrap();
    assert_eq!(result, [vec![Some(7), Some(6), None, Some(4)]]);
    assert!(
        p.output_shapes(&[vec![None, Some(6), None, None], w])
            .is_err()
    );
    let printed = p.graph.to_string();
    let g: Graph = printed.parse().unwrap();
    assert_eq!(g.to_string(), printed);
    assert_eq!(
        g.resolve(&[shape(&[7, 4, 9, 11]), shape(&[6, 2, 3, 2])])
            .unwrap()
            .output_descriptors(),
        &[shape(&[7, 6, 4, 4])]
    );
}

#[test]
fn reject_invalid_shapes_and_parameter_lists() {
    for params in [
        "0 0 0 0",
        "0 0 0 0 1 1 1 1 1 1",
        "0 0 0 0 1 0 1 1 1",
        "0 0 0 0 1 1 0 1 1",
        "0 0 0 0 1 1 1 1 0",
    ] {
        let g = format!(
            "(graph (per_row x Float32) (shared w Float32) (output (conv2d x w {params})))"
        );
        assert!(g.parse::<Graph>().is_err(), "{g}");
    }
    for filter in ["(2 3)", "(3 2 2 1)", "(6 2 0 1)"] {
        let g = format!(
            "(graph (per_row x Float32) (shared w Float32 {filter}) (output (conv2d x w 0 0 0 0 1 1 1 1 2)))"
        );
        assert!(g.parse::<Graph>().is_err(), "{g}");
    }
}
