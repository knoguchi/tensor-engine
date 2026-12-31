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
fn floating_only_operations_still_reject_int8() {
    for operator in ["(exp x)", "(add x 1)", "(softmax x)"] {
        let text = format!("(graph (shared x Int8 (2 2 2)) (output {operator}))");
        let error: TensorError = text.parse::<Graph>().unwrap_err();
        assert_eq!(error.code(), ErrorCode::UnsupportedDType, "{operator}");
    }
}

/// `(dequantize w)` as the right operand of a product gives the `Float32`
/// product. The left operand is not rounded to 8 bits, as it is for `w`.
#[test]
fn products_of_converted_matrices_are_not_rounded() {
    let x = [1.0f32, 0.003, -0.7, 100.0];
    let exact = |x: &[f32], w: &[i8]| -> Vec<f32> {
        (0..3)
            .map(|j| x[0] * f32::from(w[j]) + x[1] * f32::from(w[3 + j]))
            .collect()
    };
    let close = |result: &[f32], expected: &[f32]| {
        assert_eq!(result.len(), expected.len());
        for (x, y) in result.iter().zip(expected) {
            assert!((x - y).abs() <= y.abs() * 1e-6, "{result:?} {expected:?}");
        }
    };
    let (first, second) = WEIGHTS.split_at(6);
    let rows = [
        exact(&x[..2], first),
        exact(&x[2..], first),
        exact(&x[..2], second),
        exact(&x[2..], second),
    ];

    // Every matrix, a reshaped one, a slice, selected ones, and a vector.
    let all = "(per_row x Float32) (output (matmul x (dequantize w)))";
    close(&run(all, &[batch(&[1, 2, 2], &x)]), &rows.concat());
    let flat = "(per_row x Float32) (output (matmul x (dequantize (reshape w 4 3))))";
    let sum: Vec<f32> = (exact(&x[..2], first).iter())
        .zip(exact(&x[2..], second))
        .map(|(a, b)| a + b)
        .collect();
    close(&run(flat, &[batch(&[4], &x)]), &sum);
    let slice = "(per_row x Float32)
                 (output (matmul x (dequantize (reshape (slice w 0 1 1) 2 3))))";
    close(&run(slice, &[batch(&[2, 2], &x)]), &rows[2..].concat());
    let chosen = "(per_row x Float32) (per_row chosen UInt32)
                  (output (matmul x (dequantize (gather w chosen 0))))";
    let inputs = [batch(&[2, 1, 2], &x), batch(&[2], &[1u32, 0])];
    close(
        &run(chosen, &inputs),
        &[rows[2].clone(), rows[1].clone()].concat(),
    );

    // The same matrices with other leading dimensions, for a matrix and a vector.
    for reshape in [
        "(reshape (gather w chosen 0) _ 2 3)",
        "(reshape (gather w chosen 0) 1 _ 2 3)",
    ] {
        let body = format!(
            "(per_row x Float32) (per_row chosen UInt32)
             (output (matmul x (dequantize {reshape})))"
        );
        let inputs = [batch(&[2, 1, 2], &x), batch(&[1, 2], &[1u32, 0])];
        close(
            &run(&body, &inputs),
            &[rows[2].clone(), rows[1].clone()].concat(),
        );
    }
    let vector = "(per_row x Float32) (per_row chosen UInt32)
                  (output (matmul x (dequantize (reshape (gather w chosen 0) 2 3))))";
    let inputs = [batch(&[2], &x[..2]), batch(&[1], &[1u32])];
    close(&run(vector, &inputs), &rows[2]);
    // Other matrices than the selected ones.
    let merged = "(per_row x Float32) (per_row chosen UInt32)
                  (output (matmul x (dequantize (reshape (gather w chosen 0) 4 3))))";
    let inputs = [batch(&[4], &x), batch(&[2], &[1u32, 0])];
    let sum: Vec<f32> = (rows[2].iter().zip(&rows[1])).map(|(a, b)| a + b).collect();
    close(&run(merged, &inputs), &sum);
    // Something else also reads the selected matrices.
    let read = "(per_row x Float32) (per_row chosen UInt32)
                (let* ((g (gather w chosen 0)))
                (output (add (matmul x (dequantize g))
                    (reduce_sum (mul (dequantize (reshape g 2 2 3)) 0) 1))))";
    let inputs = [batch(&[2, 1, 2], &x), batch(&[2], &[1u32, 0])];
    let result = run(read, &inputs);
    close(&result[..3], &rows[2]);
    close(&result[result.len() - 3..], &rows[1]);

    // Something else also reads the converted matrix.
    let twice = "(per_row x Float32)
                 (let* ((d (dequantize w))) (output (matmul x (add d d))))";
    let doubled: Vec<f32> = rows.concat().iter().map(|x| x * 2.0).collect();
    close(&run(twice, &[batch(&[1, 2, 2], &x)]), &doubled);
    let shared = "(per_row x Float32)
                  (let* ((d (dequantize w))) (output (add (matmul x d) (reduce_sum (mul d 0) 1))))";
    close(&run(shared, &[batch(&[1, 2, 2], &x)]), &rows.concat());
}

#[test]
fn narrow_between_operations_but_only_after_each_dot_product() {
    let graph: Graph = "(graph (shared w Int8) (shared b Int8)
        (output (reduce_sum (add (matmul w b) b) 1)))"
        .parse()
        .unwrap();
    let inputs = [
        batch(&[2, 2, 2], &[127i8, 127, 0, 0, -128, 127, 0, 0]),
        batch(&[2, 2], &[2i8, 2, -2, 2]),
    ];
    let g = graph
        .resolve(&inputs.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let mut result = [0i8; 4];
    let mut outputs = [TensorBatchOutput {
        descriptor: g.output_descriptors()[0].clone(),
        data: MutableBufferView::from_slice(&mut result),
        rows: 1,
    }];
    execute(&g, &inputs, &mut outputs).unwrap();
    assert_eq!(result, [0, 127, -128, 2]);
}
