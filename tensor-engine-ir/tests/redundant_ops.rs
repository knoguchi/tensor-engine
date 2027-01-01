use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{Cardinality, Graph, GraphBuilder, Node};

#[test]
fn merge_after_remapping_preserves_slots_and_output_order() {
    let graph: Graph = "(graph (shared unused UInt32) (per_row x Float32) (shared w Float32)
        (let* ((a (add (abs x) (sqrt w))) (b (add (abs x) (sqrt w))))
          (output b (sub a b) a (sub b a) (sub (sqrt w) (abs x)))))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::UInt32, [5]),
        TensorDescriptor::new(DType::Float32, [3, 4]),
        TensorDescriptor::new(DType::Float32, [4]),
    ];
    let resolved = graph.resolve(&types).unwrap();
    let opt = resolved.optimized().unwrap();
    assert_eq!(opt.inputs().len(), 3);
    assert_eq!(opt.cardinality(opt.inputs()[2]), Cardinality::Shared);
    assert_eq!(
        opt.resolve(&types).unwrap().output_descriptors(),
        resolved.output_descriptors()
    );
    let &[a, diff, b, other_diff, reversed] = opt.outputs() else {
        panic!()
    };
    assert_eq!(a, b);
    assert_eq!(diff, other_diff);
    assert_ne!(a, diff);
    assert_ne!(diff, reversed);
    assert_eq!(
        opt.nodes().filter(|(id, _)| opt.is_required(*id)).count(),
        7
    );
}

#[test]
fn cancel_layout_changes_but_keep_visible_values_and_validate_the_shape() {
    let graph: Graph = "(graph (per_row x Float32)
        (let* ((t (transpose x 1 2 0))
               (u (transpose t 2 0 1))
               (r (reshape u 2 3 4))
               (s (slice r 1 0 (size x 1))))
           (output (abs (transpose s 0 1 2)) t (abs x) (transpose x 0 1 2))))"
        .parse()
        .unwrap();
    let types = [TensorDescriptor::new(DType::Float32, [2, 3, 4])];
    let resolved = graph.resolve(&types).unwrap();
    let opt = resolved.optimized().unwrap();
    assert_eq!(opt.outputs()[0], opt.outputs()[2]);
    assert!(!matches!(opt.node(opt.outputs()[3]), Node::Input { .. }));
    assert_eq!(
        opt.resolve(&types).unwrap().output_descriptors(),
        resolved.output_descriptors()
    );
    // Specializing the slice to a full axis must not silently apply to a different shape.
    assert!(
        opt.resolve(&[TensorDescriptor::new(DType::Float32, [2, 4, 3])])
            .is_err()
    );
}

#[test]
fn scalar_keys_preserve_zero_sign_and_nan_payloads() {
    let mut builder = GraphBuilder::new();
    let values = [
        0.,
        -0.,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0x7ff8_0000_0000_0002),
    ];
    let outputs = values.map(|x| builder.scalar(DType::Float64, x).unwrap());
    let graph = builder.finish(outputs).unwrap();
    let opt = graph.resolve(&[]).unwrap().optimized().unwrap();
    for (&id, expected) in opt.outputs().iter().zip(values) {
        let Node::Scalar { value, .. } = opt.node(id) else {
            panic!()
        };
        assert_eq!(value.to_bits(), expected.to_bits());
    }
}

#[test]
fn preserve_operand_order_and_parameters_across_repeated_passes() {
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32)
        (output (sub x y) (sub y x)
                (slice x 1 0 2) (slice x 1 1 2) (slice x 1 0 2)
                (transpose (transpose x 2 0 1) 0 2 1) (transpose x 2 1 0)))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [2, 3, 4]),
        TensorDescriptor::new(DType::Float32, [2, 3, 4]),
    ];
    let first = graph.resolve(&types).unwrap().optimized().unwrap();
    let second = first.resolve(&types).unwrap().optimized().unwrap();
    for g in [&first, &second] {
        let out = g.outputs();
        assert_ne!(out[0], out[1]);
        assert_ne!(out[2], out[3]);
        assert_eq!(out[2], out[4]);
        assert_eq!(out[5], out[6]);
        assert_eq!(g.nodes().filter(|(id, _)| g.is_required(*id)).count(), 7);
    }
}
