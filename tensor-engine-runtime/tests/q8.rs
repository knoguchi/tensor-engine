//! Graphs with `Q8_0` weights.

use tensor_engine_core::{
    BufferView, DType, Element, Encoding, ErrorCode, MutableBufferView, Q8Block, TensorBatch,
    TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

const N: usize = Q8Block::LEN;

/// Three `[32, 2]` matrices. Column `j` of matrix `i` has the elements
/// `(i * 2 + j + 1) * k`, where `k` is the row.
fn weights() -> Vec<Q8Block> {
    let scales = [0x3c00u16, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600];
    let values = std::array::from_fn(|k| k as i8);
    scales
        .map(|scale| Q8Block {
            scale: scale.to_le_bytes(),
            values,
        })
        .to_vec()
}

fn graph(body: &str) -> Result<Graph, ErrorCode> {
    format!("(graph (shared w Q8_0 (3 32 2)) {body})")
        .parse()
        .map_err(|error: tensor_engine_core::TensorError| error.code())
}

/// Runs a graph whose second input is a tensor of `UInt32` or `Float32`.
fn run(body: &str, shape: &[usize], input: BufferView<'_>, dtype: DType) -> Vec<f32> {
    let graph = graph(body).unwrap();
    // The text form keeps the new type and operator.
    let text = graph.to_string();
    assert_eq!(text.parse::<Graph>().unwrap().to_string(), text);
    let weights = weights();
    let inputs = [
        TensorBatch {
            descriptor: TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [3, N, 2]),
            data: BufferView::from_slice(&weights),
            rows: 1,
            is_constant: true,
        },
        TensorBatch {
            descriptor: TensorDescriptor::new(dtype, shape),
            data: input,
            rows: 1,
            is_constant: true,
        },
    ];
    let types = inputs.each_ref().map(|input| input.descriptor.clone());
    let resolved = graph.resolve(&types).unwrap();
    let descriptor = resolved.output_descriptors()[0].clone();
    let mut result = vec![0.0f32; descriptor.byte_size(1).unwrap() / 4];
    let mut outputs = [TensorBatchOutput {
        descriptor,
        data: MutableBufferView::from_slice(&mut result),
        rows: 1,
    }];
    execute(&resolved, &inputs, &mut outputs).unwrap();
    result
}

/// The elements of a matrix with these factors of the columns, by row.
fn elements(factors: [usize; 2]) -> impl Iterator<Item = f32> {
    (0..N).flat_map(move |k| factors.map(|factor| (factor * k) as f32))
}

#[test]
fn matrices_and_columns_are_selected() {
    let two: [u32; 2] = [2, 0];
    let matrices = "(per_row i UInt32) (output (dequantize (gather w i 0)))";
    let expected: Vec<f32> = elements([5, 6]).chain(elements([1, 2])).collect();
    let input = BufferView::from_slice(&two);
    assert_eq!(run(matrices, &[2], input, DType::UInt32), expected);

    // Columns 1, 0, and 1 of every matrix.
    let three: [u32; 3] = [1, 0, 1];
    let columns = "(per_row i UInt32) (output (dequantize (gather w i 2)))";
    let expected: Vec<f32> = [[2, 1, 2], [4, 3, 4], [6, 5, 6]]
        .into_iter()
        .flat_map(|factors| (0..N).flat_map(move |k| factors.map(|factor| (factor * k) as f32)))
        .collect();
    let input = BufferView::from_slice(&three);
    assert_eq!(run(columns, &[3], input, DType::UInt32), expected);
}

/// An output that another node uses too is copied.
#[test]
fn blocks_can_be_an_output() {
    let graph =
        graph("(per_row i UInt32) (let* ((m (gather w i 0))) (output m (dequantize m)))").unwrap();
    let (weights, one) = (weights(), [1u32]);
    let batch = |descriptor, data| TensorBatch {
        descriptor,
        data,
        rows: 1,
        is_constant: true,
    };
    let inputs = [
        batch(
            TensorDescriptor::encoded(DType::Float32, Encoding::Q8_0, [3, N, 2]),
            BufferView::from_slice(&weights),
        ),
        batch(
            TensorDescriptor::new(DType::UInt32, [1]),
            BufferView::from_slice(&one),
        ),
    ];
    let resolved = graph
        .resolve(&inputs.each_ref().map(|input| input.descriptor.clone()))
        .unwrap();
    let mut blocks = [weights[0]; 2];
    let mut plain = [0.0f32; 2 * N];
    let views = [
        MutableBufferView::from_slice(&mut blocks),
        MutableBufferView::from_slice(&mut plain),
    ];
    let mut outputs: Vec<_> = (resolved.output_descriptors().iter().cloned())
        .zip(views)
        .map(|(descriptor, data)| TensorBatchOutput {
            descriptor,
            data,
            rows: 1,
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs).unwrap();
    assert_eq!(blocks, weights[2..4]);
    assert!(plain.into_iter().eq(elements([3, 4])));
}

#[test]
fn products_use_the_elements() {
    let ones = vec![1.0f32; 3 * N];
    let input = BufferView::from_slice(&ones);
    let body = "(per_row x Float32) (output (matmul x w))";
    // The sum of 0..32 is 496.
    let expected = [1, 2, 3, 4, 5, 6].map(|factor| (factor * 496) as f32);
    let shape = [3, 1, N];
    assert_eq!(run(body, &shape, input, DType::Float32), expected);
}

#[test]
fn other_operators_reject_blocks() {
    for (body, code) in [
        ("(output (exp w))", ErrorCode::UnsupportedDType),
        ("(output (add w w))", ErrorCode::UnsupportedDType),
        ("(output (concat w w 0))", ErrorCode::UnsupportedDType),
        ("(output (slice w 0 0 1))", ErrorCode::UnsupportedDType),
        ("(output (reshape w 96 2))", ErrorCode::UnsupportedDType),
        ("(output (transpose w 0 2 1))", ErrorCode::UnsupportedDType),
        ("(output (matmul w w))", ErrorCode::UnsupportedDType),
        ("(output (softmax w))", ErrorCode::UnsupportedDType),
        ("(output (top_k_indices w 1))", ErrorCode::UnsupportedDType),
        // Rows of a matrix, which would divide the blocks.
        (
            "(shared i UInt32 (1)) (output (gather w i 1))",
            ErrorCode::ShapeMismatch,
        ),
        // Columns that would become more than one axis.
        (
            "(shared i UInt32 (1 1)) (output (gather w i 2))",
            ErrorCode::ShapeMismatch,
        ),
        (
            "(shared x Float32 (1)) (output (dequantize x))",
            ErrorCode::UnsupportedDType,
        ),
    ] {
        assert_eq!(graph(body).unwrap_err(), code, "{body}");
    }
}
