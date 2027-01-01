use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

#[test]
fn collisions_preserve_the_base_and_apply_in_float32_order() {
    let graph: Graph = "(graph (shared x Float32) (per_row i UInt32) (shared u Float32)
      (output (scatter x i u 0) (scatter_add x i u 0)))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [3, 2]),
        TensorDescriptor::new(DType::UInt32, [4]),
        TensorDescriptor::new(DType::Float32, [4, 2]),
    ];
    let base = [10f32, 11., 20., 21., 30., 16777216.];
    let indices = [2u32, 0, 2, 3, 1, u32::MAX, 1, 1];
    let updates = [1f32, 1., 2., 2., 4., -16777216., 8., 3.];
    let data = [
        BufferView::from_slice(&base),
        BufferView::from_slice(&indices),
        BufferView::from_slice(&updates),
    ];
    let inputs = [0, 1, 2].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 2,
        is_constant: i != 1,
        data: data[i],
    });
    let resolved = graph.resolve(&types).unwrap();
    let mut replaced = [0f32; 12];
    let mut added = [0f32; 12];
    let mut outputs = [&mut replaced, &mut added].map(|v| TensorBatchOutput {
        descriptor: types[0].clone(),
        rows: 2,
        data: MutableBufferView::from_slice(v),
    });
    execute(&resolved, &inputs, &mut outputs).unwrap();
    assert_eq!(
        replaced,
        [
            2., 2., 20., 21., 4., -16777216., 10., 11., 8., 3., 30., 16777216.
        ]
    );
    assert_eq!(
        added,
        [
            12., 13., 20., 21., 35., 0., 10., 11., 33., -16777191., 30., 16777216.
        ]
    );
}
