use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};

fn producer() -> Graph {
    "(graph (per_row x Float32) (output (abs x) (mul x x)))"
        .parse()
        .unwrap()
}

#[test]
fn preserve_reordered_aliases_and_observable_outputs() {
    let consumer:Graph="(graph (per_row a Float32) (shared bias Float32) (per_row b Float32) (output (add (mul a b) bias)))".parse().unwrap();
    let graph = producer()
        .fuse_submissions(&consumer, &[Some(0), None, Some(0)], &[1, 0])
        .unwrap();
    assert_eq!(graph.inputs().len(), 2);
    assert_eq!(graph.cardinality(graph.inputs()[1]), Cardinality::Shared);
    assert_eq!(graph.outputs().len(), 3);
    let sum = graph.outputs()[0];
    let product = graph.node(sum).operands().next().unwrap();
    assert_eq!(
        graph.node(product).operands().collect::<Vec<_>>(),
        [graph.outputs()[2]; 2]
    );
    let types = [vec![5, 3], vec![3]].map(|s| TensorDescriptor::new(DType::Float32, s));
    let resolved = graph.resolve(&types).unwrap();
    assert_eq!(resolved.output_descriptors(), vec![types[0].clone(); 3]);
}

#[test]
fn reject_invalid_or_abandoned_edges() {
    let consumer: Graph = "(graph (per_row x Float32) (output (abs x)))"
        .parse()
        .unwrap();
    for links in [vec![], vec![None], vec![Some(2)], vec![Some(0)]] {
        assert!(producer().fuse_submissions(&consumer, &links, &[]).is_err());
    }
    assert!(
        producer()
            .fuse_submissions(&consumer, &[Some(0)], &[2])
            .is_err()
    );
    let shared: Graph = "(graph (shared x Float32) (output (abs x)))"
        .parse()
        .unwrap();
    assert!(
        producer()
            .fuse_submissions(&shared, &[Some(0)], &[1])
            .is_err()
    );
}

#[test]
fn rejecting_a_dynamic_extent_rolls_back_partial_append() {
    let g: Graph = "(graph (per_row x Float32) (output (slice (abs x) 0 0 (size x 0))))"
        .parse()
        .unwrap();
    let mut builder = GraphBuilder::new();
    let input = builder.input(
        TensorType::new(DType::Float32, ShapeConstraint::Unknown),
        Cardinality::PerRow,
    );
    assert!(builder.append_graph(&g, &[input]).is_err());
    let next = builder
        .unary(tensor_engine_ir::UnaryOp::Abs, input)
        .unwrap();
    assert_eq!(next.index(), 1);
}
