use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{Cardinality, GraphBuilder, Node, ShapeConstraint, TensorType, UnaryOp};
use tensor_engine_runtime::execute;

#[test]
fn dependencies_order_and_logical_rows() {
    let mut b = GraphBuilder::new();
    let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
    let x = b.input(ty.clone(), Cardinality::PerRow);
    let w = b.input(ty.clone(), Cardinality::Shared);
    let first = b.matmul(x, w).unwrap();
    let next = b.matmul(first, w).unwrap();
    assert!(
        b.clone()
            .finish([next])
            .unwrap()
            .resolve(&[desc(&[2]), desc(&[2, 2])])
            .unwrap()
            .auto_batch()
            .is_none()
    );
    let y = b.input(ty.clone(), Cardinality::PerRow);
    let w2 = b.input(ty, Cardinality::Shared);
    let other = b.matmul(y, w2).unwrap();
    let uy = b.unary(UnaryOp::Abs, y).unwrap();
    let second = b.matmul(uy, w).unwrap();
    let twice = b.matmul(second, w).unwrap();
    let graph = b
        .finish([twice, other, first, next, second, first])
        .unwrap();
    let types = [desc(&[2]), desc(&[2, 2]), desc(&[1, 2]), desc(&[2, 2])];
    let orig = graph.resolve(&types).unwrap();
    let batched = orig.auto_batch().unwrap();
    assert_eq!(
        batched
            .nodes()
            .filter(|(_, node)| matches!(node, Node::MatMul { .. }))
            .count(),
        3
    );
    let new = batched.resolve(&types).unwrap();
    assert_eq!(orig.output_descriptors(), new.output_descriptors());
    let data: [[f32; 4]; 4] = [
        [1., 2., 3., 4.],
        [0., 1., 2., 3.],
        [-1., -2., 5., 6.],
        [2., 3., 1., 2.],
    ];
    let inputs: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, t)| TensorBatch {
            descriptor: t.clone(),
            rows: 2,
            is_constant: i % 2 == 1,
            data: BufferView::from_slice(&data[i]),
        })
        .collect();
    let mut results = Vec::new();
    for g in [&orig, &new] {
        let mut out = [[0f32; 4]; 6];
        let mut args: Vec<_> = out
            .iter_mut()
            .zip(g.output_descriptors())
            .map(|(dest, t)| TensorBatchOutput {
                descriptor: t.clone(),
                rows: 2,
                data: MutableBufferView::from_slice(dest),
            })
            .collect();
        execute(g, &inputs, &mut args).unwrap();
        results.push(out);
    }
    assert_eq!(results[0], results[1]);
}

fn desc(dims: &[usize]) -> TensorDescriptor {
    TensorDescriptor::new(DType::Float32, dims)
}

#[test]
fn only_coalesce_consecutive_slices() {
    for (order, expected) in [([1, 2, 3], 0), ([3, 1, 2], 2), ([1, 1, 3], 2)] {
        let mut b = GraphBuilder::new();
        let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
        let x = b.input(ty.clone(), Cardinality::PerRow);
        let w = b.input(ty, Cardinality::Shared);
        let outputs = order.map(|i| {
            let a = b.slice(x, 0, i, 1).unwrap();
            b.matmul(a, w).unwrap()
        });
        let graph = b.finish(outputs).unwrap();
        let types = [desc(&[5, 7]), desc(&[7, 3])];
        let opt = graph.resolve(&types).unwrap().auto_batch().unwrap();
        assert_eq!(
            opt.nodes()
                .filter(|(_, n)| matches!(n, Node::Concat { .. }))
                .count(),
            expected
        );
        assert!(opt.resolve(&[desc(&[6, 7]), desc(&[7, 3])]).is_err());
    }
}
