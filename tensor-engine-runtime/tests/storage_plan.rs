use tensor_engine_core::{DType, TensorDescriptor};
use tensor_engine_ir::{BinaryOp, Cardinality, Dim, GraphBuilder, ShapeConstraint, TensorType};
use tensor_engine_runtime::StoragePlan;

fn ty() -> TensorType {
    TensorType {
        dtype: DType::Float32,
        shape: ShapeConstraint::Unknown,
    }
}

#[test]
fn recorded_storage_tracks_readers_through_views_and_keeps_exports() {
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let bias = b.input(ty(), Cardinality::Shared);
    let sum = b.binary(BinaryOp::Add, x, bias).unwrap();
    let view = b.reshape(sum, [Dim::Fixed(2), Dim::Fixed(2)]).unwrap();
    let flat = b.reshape(view, [Dim::Fixed(4)]).unwrap();
    let square = b.binary(BinaryOp::Mul, flat, flat).unwrap();
    let out = b.binary(BinaryOp::Add, square, sum).unwrap();
    let exported = b.reshape(square, [Dim::Fixed(4)]).unwrap();
    let dead = b.binary(BinaryOp::Add, flat, bias).unwrap();
    let g = b.finish([out, exported]).unwrap();
    let d = TensorDescriptor::new(DType::Float32, [4]);
    let graph = g.resolve(&[d.clone(), d]).unwrap();
    let plan = StoragePlan::new(&graph, 3).unwrap();
    assert_eq!(plan.byte_len(bias), 16);
    assert_eq!(plan.byte_len(flat), 48);
    assert_eq!(plan.byte_len(dead), 0);
    assert_eq!(plan.owner(flat), sum);
    assert_eq!(plan.last_use(view), out.index());
    assert_eq!(plan.last_use(bias), sum.index());
    assert_eq!(plan.owner(exported), square);
    assert_eq!(plan.last_use(square), usize::MAX);
    assert_eq!(plan.last_use(out), usize::MAX);
    assert!(StoragePlan::new(&graph, usize::MAX).is_err());
}

#[test]
fn recorded_slice_has_its_own_storage_even_for_one_row() {
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let slice = b.slice(x, 0, 1, 2).unwrap();
    let g = b.finish([slice]).unwrap();
    let graph = g
        .resolve(&[TensorDescriptor::new(DType::Float32, [4])])
        .unwrap();
    let plan = StoragePlan::new(&graph, 1).unwrap();
    assert_eq!(plan.owner(slice), slice);
    assert_eq!(plan.byte_len(slice), 8);
    assert_eq!(plan.last_use(x), slice.index());
}

#[test]
fn persistent_plan_reuses_larger_scratch_and_protects_exports() {
    use tensor_engine_runtime::{Allocation, BufferPlan};
    let mut b = GraphBuilder::new();
    let x = b.input(ty(), Cardinality::PerRow);
    let a = b.binary(BinaryOp::Add, x, x).unwrap();
    let b2 = b.binary(BinaryOp::Add, a, a).unwrap();
    let slice = b.slice(b2, 0, 1, 2).unwrap();
    let view = b.reshape(slice, [Dim::Fixed(2)]).unwrap();
    let out = b.binary(BinaryOp::Add, view, view).unwrap();
    let export = b.reshape(out, [Dim::Fixed(2)]).unwrap();
    let g = b.finish([export]).unwrap();
    let graph = g
        .resolve(&[TensorDescriptor::new(DType::Float32, [4])])
        .unwrap();
    assert!(BufferPlan::new(&graph, 0).is_err());
    let p = BufferPlan::new(&graph, 3).unwrap();
    assert_eq!(p.binding(view), a);
    assert_eq!(p.binding(slice), a);
    assert_eq!(p.binding(export), out);
    assert_eq!(
        p.allocations(),
        &[
            (x, Allocation::Io(16)),
            (a, Allocation::Common(48)),
            (b2, Allocation::Common(48)),
            (out, Allocation::Io(8))
        ]
    );
    assert_eq!(p.bytes(3).unwrap(), 168);
    assert_eq!(p.bytes(4).unwrap(), 192);
    assert!(p.bytes(usize::MAX).is_err());
}
