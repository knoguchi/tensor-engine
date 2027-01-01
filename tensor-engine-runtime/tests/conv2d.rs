use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

#[test]
fn asymmetric_filter_and_independent_groups() {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32)
        (output (conv2d x w 0 0 0 0 1 1 1 1 2)))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [2, 3, 3]),
        TensorDescriptor::new(DType::Float32, [2, 1, 2, 2]),
    ];
    let resolved = graph.resolve(&types).unwrap();
    let x = [
        1f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 20., 30., 40., 50., 60., 70., 80., 90.,
    ];
    let w = [1f32, 2., 3., 4., 0., 1., 0., 0.];
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 1,
        is_constant: i == 1,
        data: BufferView::from_slice::<f32>(if i == 0 { &x } else { &w }),
    });
    let mut values = [0f32; 8];
    let mut out = [TensorBatchOutput {
        descriptor: resolved.output_descriptors()[0].clone(),
        rows: 1,
        data: MutableBufferView::from_slice(&mut values),
    }];
    execute(&resolved, &inputs, &mut out).unwrap();
    assert_eq!(values, [37., 47., 67., 77., 20., 30., 50., 60.]);
}
