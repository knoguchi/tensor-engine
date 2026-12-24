//! Graphs with `Int8` weights and separate scales.

use tensor_core::{
    BufferView, DType, Element, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_ir::Graph;
use tensor_runtime::execute;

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
    let text = format!("tensor-graph 1\ninput Int8 shared fixed 2 2 3\n{body}");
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
    let body = "input Float32 shared fixed 2 1 3\ninput Float32 per_row unknown\n\
                input UInt32 per_row unknown\ngather 0 3 0\nmatmul 2 4\ngather 1 3 0\n\
                mul 5 6\noutput 7";
    let scales = [1.0f32, 1.0, 1.0, 0.5, 1.0, 2.0];
    let inputs = [
        batch(&[2, 1, 3], &scales),
        batch(&[1, 1, 2], &[1.0f32, 2.0]),
        batch(&[2], &[1u32, 0]),
    ];
    assert_eq!(run(body, &inputs), [-65.0, 129.0, 40.0, 9.0, 12.0, 15.0]);
}

#[test]
fn elements_can_be_moved_and_converted() {
    let body =
        "slice 0 0 1 1\nreshape 1 2 3\ntranspose 2 1 0\nconcat 3 3 1\ndequantize 4\noutput 5";
    let expected = [
        -128.0, -1.0, -128.0, -1.0, 127.0, 1.0, 127.0, 1.0, 0.0, 10.0, 0.0, 10.0,
    ];
    assert_eq!(run(body, &[]), expected);
}

#[test]
fn there_is_no_8_bit_arithmetic() {
    for line in [
        "exp 0",
        "add 0 0",
        "matmul 0 0",
        "softmax 0",
        "reduce_sum 0 1",
    ] {
        let text = format!("tensor-graph 1\ninput Int8 shared fixed 2 2 2\n{line}\noutput 1");
        let error: TensorError = text.parse::<Graph>().unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnsupportedDType, "{line}");
    }
}
