use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

#[test]
fn ordered_outputs_keep_float_exceptions_and_shared_broadcasts() {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32)
        (let* ((a (add x (abs w))) (b (add x (abs w))))
         (output (sub a b) a (mul x 0) b (add x 0) (add x -0.0))))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [4]),
        TensorDescriptor::new(DType::Float32, [4]),
    ];
    let x = [
        -0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.,
        1.,
        2.,
        3.,
    ];
    let w = [-1f32, -2., 3., -4.];
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 2,
        is_constant: i == 1,
        data: BufferView::from_slice::<f32>(if i == 0 { &x } else { &w }),
    });
    let run = |graph: &Graph| {
        let resolved = graph.resolve(&types).unwrap();
        let mut data = [[0f32; 8]; 6];
        let mut outputs = data.each_mut().map(|v| TensorBatchOutput {
            descriptor: types[0].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(v),
        });
        execute(&resolved, &inputs, &mut outputs).unwrap();
        data.map(|values| values.map(f32::to_bits))
    };
    let opt = graph.resolve(&types).unwrap().optimized().unwrap();
    let actual = run(&opt);
    assert_eq!(actual, run(&graph));
    let [diff, a, zero_product, b, plus_zero, minus_zero] = actual;
    assert_eq!(a, b);
    assert_eq!(a[4..], [1f32, 3., 5., 7.].map(f32::to_bits));
    for i in 1..4 {
        assert!(f32::from_bits(diff[i]).is_nan());
        assert!(f32::from_bits(zero_product[i]).is_nan());
    }
    assert_eq!(plus_zero[0], 0f32.to_bits());
    assert_eq!(minus_zero[0], (-0f32).to_bits());
}
