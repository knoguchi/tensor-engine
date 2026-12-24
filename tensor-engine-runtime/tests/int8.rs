//! Graphs with `Int8` weights and separate scales.

use tensor_engine_core::{
    BufferView, DType, Element, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

fn batch<'a, T: Element>(shape: &[usize], data: &'a [T]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(T::DTYPE, shape),
        data: BufferView::from_slice(data),
        rows: 1,
        is_constant: true,
    }
}

/// Two `[2, 3]` matrices.
const WEIGHTS: [i8; 12] = [1, 2, 3, 4, 5, 6, -128, 127, 0, -1, 1, 10];

fn run(body: &str, inputs: &[TensorBatch<'_>]) -> Vec<f32> {
    let text = format!("(graph (shared w Int8 (2 2 3)) {body})");
    let graph: Graph = text.parse().unwrap();
    assert_eq!(
        graph.to_string().parse::<Graph>().unwrap().to_string(),
        graph.to_string()
    );
    let mut all = vec![batch(&[2, 2, 3], &WEIGHTS)];
    all.extend_from_slice(inputs);
    let types: Vec<_> = all.iter().map(|input| input.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let descriptor = resolved.output_descriptors()[0].clone();
    assert_eq!(descriptor.dtype, DType::Float32);
    let mut result = vec![0.0f32; descriptor.byte_size(1).unwrap() / 4];
    let mut outputs = [TensorBatchOutput {
        descriptor,
        data: MutableBufferView::from_slice(&mut result),
        rows: 1,
    }];
    execute(&resolved, &all, &mut outputs).unwrap();
    result
}

#[test]
fn products_of_selected_matrices_are_scaled() {
    let body = "(shared scales Float32 (2 1 3)) (per_row x Float32) (per_row chosen UInt32)
                (output (mul (matmul x (gather w chosen 0)) (gather scales chosen 0)))";
    let scales = [1.0f32, 1.0, 1.0, 0.5, 1.0, 2.0];
    // With 127 as the largest element, integers are not rounded.
    let inputs = [
        batch(&[2, 1, 3], &scales),
        batch(&[1, 1, 2], &[127.0f32, -64.0]),
        batch(&[2], &[1u32, 0]),
    ];
    let expected = [-8096.0, 16065.0, -1280.0, -129.0, -66.0, -3.0];
    assert_eq!(run(body, &inputs), expected);
}

#[test]
fn elements_can_be_moved_and_converted() {
    let body = "(let* ((a (transpose (reshape (slice w 0 1 1) 2 3) 1 0)))
                (output (dequantize (concat a a 1))))";
    let expected = [
        -128.0, -1.0, -128.0, -1.0, 127.0, 1.0, 127.0, 1.0, 0.0, 10.0, 0.0, 10.0,
    ];
    assert_eq!(run(body, &[]), expected);
}

#[test]
fn there_is_no_8_bit_arithmetic() {
    for operator in [
        "(exp x)",
        "(add x x)",
        "(add x 1)",
        "(matmul x x)",
        "(softmax x)",
        "(reduce_sum x 1)",
    ] {
        let text = format!("(graph (shared x Int8 (2 2 2)) (output {operator}))");
        let error: TensorError = text.parse::<Graph>().unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnsupportedDType, "{operator}");
    }
}
