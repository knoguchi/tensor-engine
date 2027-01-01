use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{
    BatchStages, Cardinality, Graph, GraphBuilder, Node, ShapeConstraint, TensorType,
};

fn f32_type() -> TensorType {
    TensorType::new(DType::Float32, ShapeConstraint::Unknown)
}

fn desc(shape: &[usize]) -> TensorDescriptor {
    TensorDescriptor::new(DType::Float32, shape)
}

// Two consecutive projections of each row. The second matrix selects
// products by position, including repeated or permuted rows.
fn chain(rows: usize, order: &[usize], expose: bool) -> Graph {
    let mut b = GraphBuilder::new();
    let x = b.input(f32_type(), Cardinality::PerRow);
    let w = b.input(f32_type(), Cardinality::Shared);
    let v = b.input(f32_type(), Cardinality::Shared);
    let first: Vec<_> = (0..rows)
        .map(|i| {
            let row = b.slice(x, 0, i, 1).unwrap();
            b.matmul(row, w).unwrap()
        })
        .collect();
    let mut out: Vec<_> = order
        .iter()
        .map(|&i| b.matmul(first[i], v).unwrap())
        .collect();
    if expose {
        out.extend(first);
    }
    b.finish(out).unwrap()
}

#[test]
fn width_controls_live_intermediate_matrices() {
    let types = [desc(&[5, 3]), desc(&[3, 17]), desc(&[17, 2])];
    let g = chain(5, &[0, 1, 2, 3, 4], false);
    let old = g.resolve(&types).unwrap();
    for width in [0, 1] {
        assert!(old.batch_stages(width).is_none());
    }
    for (cap, width, saved, reused) in [
        (2, 2, 4, 2),
        (3, 3, 6, 2),
        (4, 4, 6, 1),
        (usize::MAX, 5, 8, 1),
    ] {
        let (graph, stats) = old.batch_stages(cap).unwrap();
        assert_eq!(
            stats,
            BatchStages {
                width,
                products_saved: saved,
                matrix_reuses: reused,
                packed_bytes: 0
            }
        );
        let new = graph.resolve(&types).unwrap();
        assert_eq!(new.output_descriptors(), old.output_descriptors());
        let mut products = 0;
        for (id, node) in graph.nodes() {
            assert!(graph.is_required(id));
            assert!(!matches!(node, Node::Concat { .. }));
            if let Node::MatMul { lhs, rhs } = *node {
                // The producer and its consumer precede the next producer.
                assert_eq!(rhs, graph.inputs()[1 + products % 2]);
                if products % 2 == 1 {
                    assert!(matches!(graph.node(lhs), Node::MatMul { .. }));
                }
                assert!(new.descriptor(id).unwrap().shape[0] <= width);
                products += 1;
            }
        }
        assert_eq!(products, 10 - saved);
    }
}

#[test]
fn contiguous_subset_can_reuse_a_live_matrix_but_arbitrary_rows_must_pack() {
    let types = [desc(&[4, 3]), desc(&[3, 17]), desc(&[17, 2])];
    for (order, reuse, packed) in [([1, 2], 1, 0), ([2, 1], 0, 136), ([2, 2], 0, 136)] {
        let g = chain(4, &order, true);
        let old = g.resolve(&types).unwrap();
        let (graph, stats) = old.batch_stages(4).unwrap();
        assert_eq!(stats.matrix_reuses, reuse);
        assert_eq!(stats.packed_bytes, packed);
        let new = graph.resolve(&types).unwrap();
        assert_eq!(old.output_descriptors(), new.output_descriptors());
        assert_eq!(
            graph
                .nodes()
                .filter(|(_, n)| matches!(n, Node::Concat { .. }))
                .count(),
            1 - reuse
        );
    }
}

#[test]
fn separate_mixed_rank_inputs_pack_only_the_first_stage() {
    let mut b = GraphBuilder::new();
    let w = b.input(f32_type(), Cardinality::Shared);
    let x = b.input(f32_type(), Cardinality::PerRow);
    let y = b.input(f32_type(), Cardinality::PerRow);
    let a = b.matmul(x, w).unwrap();
    let c = b.matmul(y, w).unwrap();
    let p = b.matmul(a, w).unwrap();
    let q = b.matmul(c, w).unwrap();
    let g = b.finish([q, p, q]).unwrap();
    let types = [desc(&[3, 3]), desc(&[3]), desc(&[1, 3])];
    let old = g.resolve(&types).unwrap();
    let (graph, stats) = old.batch_stages(2).unwrap();
    assert_eq!((stats.matrix_reuses, stats.packed_bytes), (1, 24));
    assert_eq!(graph.outputs()[0], graph.outputs()[2]);
    assert_eq!(
        old.output_descriptors(),
        graph.resolve(&types).unwrap().output_descriptors()
    );
    assert!(
        graph
            .resolve(&[desc(&[4, 4]), desc(&[4]), desc(&[1, 4])])
            .is_err()
    );
}
