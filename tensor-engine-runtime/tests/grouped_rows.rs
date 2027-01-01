use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{Cardinality, GraphBuilder, ShapeConstraint, TensorType};

#[test]
fn repeated_choices_keep_the_original_order() {
    let mut b = GraphBuilder::new();
    let mut input = |dtype, card| b.input(TensorType::new(dtype, ShapeConstraint::Unknown), card);
    let rows = input(DType::Float32, Cardinality::PerRow);
    let bank = input(DType::Float32, Cardinality::Shared);
    let ids = input(DType::UInt32, Cardinality::PerRow);
    let result = b.grouped_matmul(rows, bank, ids).unwrap();
    let g = b.finish([result]).unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [2, 1, 1, 2]),
        TensorDescriptor::new(DType::Float32, [3, 2, 1]),
        TensorDescriptor::new(DType::UInt32, [2, 2]),
    ];
    let graph = g.resolve(&types).unwrap();
    let data = [
        BufferView::from_slice(&[2f32, 3., 4., 5.]),
        BufferView::from_slice(&[1f32, 0., 0., 1., 2., 3.]),
        BufferView::from_slice(&[2u32, 0, 2, 2]),
    ];
    let args: Vec<_> = types
        .into_iter()
        .enumerate()
        .map(|(i, descriptor)| TensorBatch {
            descriptor,
            rows: 1,
            is_constant: i == 1,
            data: data[i],
        })
        .collect();
    let mut values = [0f32; 4];
    tensor_engine_runtime::execute(
        &graph,
        &args,
        &mut [TensorBatchOutput {
            descriptor: TensorDescriptor::new(DType::Float32, [2, 2, 1, 1]),
            rows: 1,
            data: MutableBufferView::from_slice(&mut values),
        }],
    )
    .unwrap();
    assert_eq!(values, [13., 2., 23., 23.]);
}
