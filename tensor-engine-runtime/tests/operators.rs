//! Operators other than the matrix product of `execute.rs`, and how graphs
//! of them are executed.

use tensor_engine_core::{
    BufferView, DType, Element, ErrorCode, MutableBufferView, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_ir::{
    BinaryOp, Cardinality, Dim, Graph, GraphBuilder, ShapeConstraint, TensorType, UnaryOp, ValueId,
};
use tensor_engine_runtime::execute;

use Cardinality::{PerRow, Shared};
use DType::{Float32, Float64, UInt32};

#[derive(Clone, Debug, PartialEq)]
enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U32(Vec<u32>),
}

impl Data {
    fn new(dtype: DType, len: usize) -> Self {
        match dtype {
            Float32 => Data::F32(vec![0.0; len]),
            Float64 => Data::F64(vec![0.0; len]),
            _ => Data::U32(vec![0; len]),
        }
    }

    fn view(&self) -> BufferView<'_> {
        match self {
            Data::F32(data) => BufferView::from_slice(data),
            Data::F64(data) => BufferView::from_slice(data),
            Data::U32(data) => BufferView::from_slice(data),
        }
    }

    fn view_mut(&mut self) -> MutableBufferView<'_> {
        match self {
            Data::F32(data) => MutableBufferView::from_slice(data),
            Data::F64(data) => MutableBufferView::from_slice(data),
            Data::U32(data) => MutableBufferView::from_slice(data),
        }
    }

    /// Whether the elements are the same except for rounding.
    fn is_close(&self, other: &Data) -> bool {
        fn close(a: &[f64], b: &[f64], tolerance: f64) -> bool {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| (a - b).abs() <= tolerance * b.abs().max(1.0))
        }
        match (self, other) {
            (Data::F32(a), Data::F32(b)) => {
                let wide = |x: &[f32]| x.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
                close(&wide(a), &wide(b), 1e-6)
            }
            (Data::F64(a), Data::F64(b)) => close(a, b, 1e-14),
            _ => self == other,
        }
    }
}

#[derive(Clone, Debug)]
struct Operand {
    descriptor: TensorDescriptor,
    data: Data,
    is_constant: bool,
}

fn operand<T: Element>(shape: &[usize], data: Data, is_constant: bool) -> Operand {
    Operand {
        descriptor: TensorDescriptor::new(T::DTYPE, shape),
        data,
        is_constant,
    }
}

fn run(graph: &Graph, operands: &[Operand], rows: usize) -> Result<Vec<Data>, TensorError> {
    let types: Vec<_> = operands.iter().map(|o| o.descriptor.clone()).collect();
    let resolved = graph.resolve(&types)?;
    let inputs: Vec<_> = operands
        .iter()
        .map(|operand| TensorBatch {
            descriptor: operand.descriptor.clone(),
            data: operand.data.view(),
            rows,
            is_constant: operand.is_constant,
        })
        .collect();
    let mut results: Vec<_> = resolved
        .output_descriptors()
        .iter()
        .map(|ty| Data::new(ty.dtype, ty.byte_size(rows).unwrap() / ty.dtype.block().1))
        .collect();
    let mut outputs: Vec<_> = results
        .iter_mut()
        .zip(resolved.output_descriptors())
        .map(|(data, descriptor)| TensorBatchOutput {
            descriptor: descriptor.clone(),
            data: data.view_mut(),
            rows,
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs)?;
    Ok(results)
}

fn unknown(dtype: DType) -> TensorType {
    TensorType {
        dtype,
        shape: ShapeConstraint::Unknown,
    }
}

fn build(op: &str, builder: &mut GraphBuilder, v: &[ValueId]) -> Result<ValueId, TensorError> {
    let mut words = op.split(' ');
    let name = words.next().unwrap();
    if name == "reshape" {
        let dims: Vec<_> = words
            .map(|word| match word.strip_prefix('=') {
                Some(axis) => Dim::Same(axis.parse().unwrap()),
                None if word == "_" => Dim::Infer,
                None => Dim::Fixed(word.parse().unwrap()),
            })
            .collect();
        return builder.reshape(v[0], dims);
    }
    let n: Vec<usize> = words.map(|word| word.parse().unwrap()).collect();
    match name {
        "exp" => builder.unary(UnaryOp::Exp, v[0]),
        "sqrt" => builder.unary(UnaryOp::Sqrt, v[0]),
        "reciprocal" => builder.unary(UnaryOp::Reciprocal, v[0]),
        "add" => builder.binary(BinaryOp::Add, v[0], v[1]),
        "mul" => builder.binary(BinaryOp::Mul, v[0], v[1]),
        "reduce_sum" => builder.reduce_sum(v[0], n[0]),
        "softmax" => builder.softmax(v[0]),
        "concat" => builder.concat(v[0], v[1], n[0]),
        "slice" => builder.slice(v[0], n[0], n[1], n[2]),
        "transpose" => builder.transpose(v[0], n),
        "gather" => builder.gather(v[0], v[1], n[0]),
        "top_k_values" => builder.top_k_values(v[0], n[0]),
        "top_k_indices" => builder.top_k_indices(v[0], n[0]),
        "matmul" => builder.matmul(v[0], v[1]),
        "gather_matmul" => {
            let selected = builder.gather(v[1], v[2], 0)?;
            builder.matmul(v[0], selected)
        }
        _ => panic!("unknown operator {op}"),
    }
}

fn parse(line: &str) -> Operand {
    let fields: Vec<_> = line.split(';').collect();
    fn values<T: std::str::FromStr<Err: std::fmt::Debug>>(text: &str) -> Vec<T> {
        text.split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect()
    }
    let shape = fields[3]
        .split(',')
        .filter(|dim| !dim.is_empty())
        .map(|dim| dim.parse().unwrap())
        .collect::<Vec<usize>>();
    let (dtype, data) = match fields[1] {
        // NumPy printed the exact value as `f64`.
        "float32" => {
            let wide: Vec<f64> = values(fields[4]);
            (
                Float32,
                Data::F32(wide.into_iter().map(|x| x as f32).collect()),
            )
        }
        "float64" => (Float64, Data::F64(values(fields[4]))),
        "uint32" => (UInt32, Data::U32(values(fields[4]))),
        other => panic!("unknown dtype {other}"),
    };
    Operand {
        descriptor: TensorDescriptor::new(dtype, shape),
        data,
        is_constant: fields[2] == "constant",
    }
}

#[test]
fn operators_match_numpy() {
    let text = include_str!("numpy/cases.txt");
    let mut cases = 0;
    for case in text.split("case;").skip(1) {
        let mut lines = case.lines();
        let op = lines.next().unwrap();
        let (operands, results): (Vec<_>, Vec<_>) =
            lines.partition(|line| line.starts_with("operand;"));
        let operands: Vec<_> = operands.into_iter().map(parse).collect();
        let expected = parse(results[0]);

        // Constant operands are tested as shared and as per-row values, with
        // known and with unknown shapes.
        for (is_shared, is_fixed) in [(false, false), (true, true)] {
            let mut builder = GraphBuilder::new();
            let ids: Vec<_> = operands
                .iter()
                .map(|operand| {
                    let mut ty = unknown(operand.descriptor.dtype);
                    if is_fixed {
                        ty.shape = ShapeConstraint::Fixed(operand.descriptor.shape.clone());
                    }
                    let is_shared = is_shared && operand.is_constant;
                    builder.input(ty, if is_shared { Shared } else { PerRow })
                })
                .collect();
            let output = build(op, &mut builder, &ids).unwrap();
            let graph = builder.finish([output]).unwrap();
            // The text form must give the same graph.
            let graph: Graph = graph.to_string().parse().unwrap();
            let ty = graph.value_type(output);
            assert_eq!(ty.dtype, expected.descriptor.dtype, "{op}");
            if is_fixed {
                let shape = ShapeConstraint::Fixed(expected.descriptor.shape.clone());
                assert_eq!(ty.shape, shape, "{op}");
            }
            let actual = run(&graph, &operands, 3).unwrap();
            assert!(
                actual[0].is_close(&expected.data),
                "{op} of {operands:?} is {actual:?}, expected {expected:?}"
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 496);
}

#[test]
fn outputs_may_be_shared_reshaped_reused_and_repeated() {
    let mut b = GraphBuilder::new();
    let x = b.input(unknown(Float32), PerRow);
    let w = b.input(unknown(Float32), Shared);
    let two = b.scalar(Float32, 2.0).unwrap();
    let doubled = b.binary(BinaryOp::Mul, x, two).unwrap();
    let flat = b.reshape(doubled, [Dim::Infer]).unwrap();
    let shared = b.binary(BinaryOp::Add, w, two).unwrap();
    let sum = b.binary(BinaryOp::Add, flat, shared).unwrap();
    let input = b.reshape(x, [Dim::Infer]).unwrap();
    let graph = b
        .finish([sum, doubled, flat, shared, sum, input, two])
        .unwrap();

    let x = vec![1.0, 2.0, 3.0, 4.0];
    let operands = [
        operand::<f32>(&[1, 2], Data::F32(x.clone()), false),
        operand::<f32>(&[2], Data::F32(vec![10.0, 20.0]), true),
    ];
    let sum = Data::F32(vec![14.0, 26.0, 18.0, 30.0]);
    let doubled = Data::F32(vec![2.0, 4.0, 6.0, 8.0]);
    let expected = [
        sum.clone(),
        doubled.clone(),
        doubled,
        Data::F32(vec![12.0, 22.0, 12.0, 22.0]),
        sum,
        Data::F32(x),
        Data::F32(vec![2.0, 2.0]),
    ];
    assert_eq!(run(&graph, &operands, 2).unwrap(), expected);
}

#[test]
fn selected_matrices_can_have_other_readers() {
    for is_output in [false, true] {
        let mut b = GraphBuilder::new();
        let x = b.input(unknown(Float32), PerRow);
        let matrices = b.input(unknown(Float32), Shared);
        let indices = b.input(unknown(UInt32), PerRow);
        let selected = b.gather(matrices, indices, 0).unwrap();
        let product = b.matmul(x, selected).unwrap();
        let sum = b.reduce_sum(selected, 0).unwrap();
        let other = if is_output { selected } else { sum };
        let graph = b.finish([product, other]).unwrap();
        let operands = [
            operand::<f32>(&[1, 1], Data::F32(vec![10.0]), true),
            operand::<f32>(&[3, 1, 1], Data::F32(vec![1.0, 2.0, 3.0]), true),
            operand::<u32>(&[2], Data::U32(vec![2, 0]), false),
        ];
        let other = if is_output { vec![3.0, 1.0] } else { vec![4.0] };
        assert_eq!(
            run(&graph, &operands, 1).unwrap(),
            [Data::F32(vec![30.0, 10.0]), Data::F32(other)]
        );
    }
}

#[test]
fn indices_are_checked() {
    for with_matmul in [false, true] {
        let mut b = GraphBuilder::new();
        let x = b.input(unknown(Float32), PerRow);
        let indices = b.input(unknown(UInt32), PerRow);
        let mut output = b.gather(x, indices, 0).unwrap();
        if with_matmul {
            let one = b.scalar(Float32, 1.0).unwrap();
            let lhs = b.reshape(one, [Dim::Fixed(1), Dim::Fixed(1)]).unwrap();
            output = b.matmul(lhs, output).unwrap();
        }
        let graph = b.finish([output]).unwrap();
        let operands = [
            operand::<f32>(&[2, 1, 1], Data::F32(vec![0.0; 2]), true),
            operand::<u32>(&[1], Data::U32(vec![1, 2]), false),
        ];
        let error = run(&graph, &operands, 2).unwrap_err();
        assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
    }
}

#[test]
fn invalid_operands_are_rejected_when_the_graph_is_built() {
    use ErrorCode::*;
    let check = |code, types: &[(DType, &[usize])], op: &str| {
        let mut builder = GraphBuilder::new();
        let ids: Vec<_> = types
            .iter()
            .map(|&(dtype, shape)| {
                let shape = ShapeConstraint::Fixed(shape.to_vec());
                builder.input(TensorType { dtype, shape }, PerRow)
            })
            .collect();
        let error = build(op, &mut builder, &ids).unwrap_err();
        assert_eq!(error.code(), code, "{op} of {types:?}");
    };
    check(DTypeMismatch, &[(Float32, &[2]), (Float64, &[2])], "add");
    check(
        DTypeMismatch,
        &[(Float32, &[2]), (Float64, &[2])],
        "concat 0",
    );
    check(
        DTypeMismatch,
        &[(Float32, &[2]), (Float32, &[2])],
        "gather 0",
    );
    check(UnsupportedDType, &[(UInt32, &[2]), (UInt32, &[2])], "mul");
    for op in ["exp", "softmax", "reduce_sum 0", "top_k_indices 1"] {
        check(UnsupportedDType, &[(UInt32, &[2])], op);
    }
    check(ShapeMismatch, &[(Float32, &[2]), (Float32, &[3])], "add");
    check(
        ShapeMismatch,
        &[(Float32, &[2, 2]), (Float32, &[3, 3])],
        "concat 0",
    );
    for op in [
        "reduce_sum 2",
        "slice 0 1 2",
        "slice 2 0 0",
        "reshape 5",
        "reshape _ _",
        "reshape =2 _",
        "reshape 0 _",
        "transpose 0",
        "transpose 0 0",
        "transpose 1 2",
        "top_k_values 4",
    ] {
        check(ShapeMismatch, &[(Float32, &[2, 3])], op);
    }
    check(ShapeMismatch, &[(Float32, &[])], "softmax");
    check(
        ShapeMismatch,
        &[(Float32, &[2]), (UInt32, &[1])],
        "gather 1",
    );
}

/// One position of the last axis, as a channel of an image, or of another one.
#[test]
fn slices_of_one_position() {
    let mut builder = GraphBuilder::new();
    let x = builder.input(unknown(Float32), PerRow);
    let channel = builder.slice(x, 2, 1, 1).unwrap();
    let line = builder.slice(x, 1, 1, 1).unwrap();
    let graph = builder.finish([channel, line]).unwrap();
    let data = (0..24).map(|i| i as f32).collect();
    let x = operand::<f32>(&[2, 2, 3], Data::F32(data), false);
    let results = run(&graph, &[x], 2).unwrap();
    let channels = vec![1.0, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0, 22.0];
    assert_eq!(results[0], Data::F32(channels));
    let lines = vec![
        3.0, 4.0, 5.0, 9.0, 10.0, 11.0, 15.0, 16.0, 17.0, 21.0, 22.0, 23.0,
    ];
    assert_eq!(results[1], Data::F32(lines));
}

/// Slices of the first axis are used in place when there is one row.
#[test]
fn slices_of_slices() {
    let mut builder = GraphBuilder::new();
    let x = builder.input(unknown(Float32), PerRow);
    // [3, 2, 2] -> [1, 2, 2] -> [2, 2] -> [1, 2]
    let matrix = builder.slice(x, 0, 1, 1).unwrap();
    let matrix = builder
        .reshape(matrix, [Dim::Same(1), Dim::Same(2)])
        .unwrap();
    let vector = builder.slice(matrix, 0, 1, 1).unwrap();
    // The second axis can be sliced in place too, now that the first is 1.
    let element = builder.slice(vector, 1, 1, 1).unwrap();
    let sum = builder.binary(BinaryOp::Add, matrix, element).unwrap();
    let graph = builder.finish([matrix, vector, element, sum]).unwrap();
    for rows in [1, 2] {
        let data = (0..12 * rows).map(|i| i as f32).collect();
        let x = operand::<f32>(&[3, 2, 2], Data::F32(data), false);
        let results = run(&graph, &[x], rows).unwrap();
        let expect = |of_row: &dyn Fn(f32) -> Vec<f32>| {
            Data::F32(
                (0..rows)
                    .flat_map(|row| of_row(12.0 * row as f32))
                    .collect(),
            )
        };
        assert_eq!(
            results[0],
            expect(&|r| vec![r + 4.0, r + 5.0, r + 6.0, r + 7.0])
        );
        assert_eq!(results[1], expect(&|r| vec![r + 6.0, r + 7.0]));
        assert_eq!(results[2], expect(&|r| vec![r + 7.0]));
        let sums = |r: f32| [4.0, 5.0, 6.0, 7.0].map(|x| r + x + r + 7.0).to_vec();
        assert_eq!(results[3], expect(&sums));
    }
}

/// Comparisons, reductions and cumulative operators, also of NaN and
/// infinity, for lines that are shorter and longer than a vector.
#[test]
fn comparisons_reductions_and_cumulative_operators() {
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
    let compute = |body: &str, shapes: &[&[usize]], values: &[&[f32]]| {
        let graph = match shapes.len() {
            1 => format!("(graph (per_row x Float32) (output {body}))"),
            _ => format!("(graph (per_row x Float32) (per_row y Float32) (output {body}))"),
        };
        let graph: Graph = graph.parse().unwrap();
        // The text form has the operator.
        let graph: Graph = graph.to_string().parse().unwrap();
        let operands: Vec<_> = (shapes.iter().zip(values))
            .map(|(shape, values)| operand::<f32>(shape, Data::F32(values.to_vec()), false))
            .collect();
        match run(&graph, &operands, 1).unwrap().remove(0) {
            Data::F32(values) => values,
            other => panic!("{body} gives {other:?}"),
        }
    };
    let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    let (x, y) = ([1.0, NAN, 3.0, -INF, -0.0], [2.0, 2.0, 0.0, NAN, 0.0]);
    for (body, expected) in [
        ("(max x y)", [2.0, 2.0, 3.0, -INF, 0.0]),
        ("(min x y)", [1.0, 2.0, 0.0, -INF, 0.0]),
        ("(less x y)", [1.0, 0.0, 0.0, 0.0, 0.0]),
        ("(equal x y)", [0.0, 0.0, 0.0, 0.0, 1.0]),
    ] {
        assert_eq!(compute(body, &[&[5], &[5]], &[&x, &y]), expected, "{body}");
    }
    let kept = compute("(keep x y)", &[&[5], &[5]], &[&x, &y]);
    assert_eq!(bits(&kept), bits(&[1.0, NAN, -0.0, -INF, -0.0]));
    assert_eq!(compute("(abs x)", &[&[2]], &[&[-1.5, -INF]]), [1.5, INF]);

    // Out of range numbers are clipped, so the last one gives the last position.
    let positions = "(gather x (to_uint32 (min y 4.5)) 0)";
    let (x, y) = ([10.0, 11.0, 12.0, 13.0, 14.0], [2.9, -3.0, NAN, 0.0, INF]);
    let result = compute(positions, &[&[5], &[5]], &[&x, &y]);
    assert_eq!(result, [12.0, 10.0, 14.0, 10.0, 14.0]);

    let matrix = [1.0, -2.0, 3.0, 4.0, NAN, 0.5];
    for (body, expected) in [
        ("(reduce_max x 0)", &[4.0, -2.0, 3.0][..]),
        ("(reduce_min x 1)", &[-2.0, 0.5]),
        ("(reduce_prod (slice x 1 0 1) 0)", &[4.0]),
        ("(cumulative_max x)", &[1.0, 1.0, 3.0, 4.0, 4.0, 4.0]),
        ("(cumulative_min x)", &[1.0, -2.0, -2.0, 4.0, 4.0, 0.5]),
        ("(cumulative_sum (slice x 0 0 1))", &[1.0, -1.0, 2.0]),
    ] {
        assert_eq!(compute(body, &[&[2, 3]], &[&matrix]), expected, "{body}");
    }
    for body in ["(reduce_max x 0)", "(reduce_min x 0)", "(cumulative_max x)"] {
        let result = compute(body, &[&[20]], &[&[NAN; 20]]);
        assert!(result.iter().all(|x| x.is_nan()), "{body}");
    }
    let long: Vec<f32> = (0..100).map(|i| (i * 37 % 101) as f32).collect();
    assert_eq!(compute("(reduce_max x 0)", &[&[100]], &[&long]), [100.0]);
    assert_eq!(compute("(reduce_min x 0)", &[&[100]], &[&long]), [0.0]);
    let ones: Vec<f32> = (0..100)
        .map(|i| if i % 10 == 3 { -2.0 } else { 1.0 })
        .collect();
    assert_eq!(compute("(reduce_prod x 0)", &[&[100]], &[&ones]), [1024.0]);
}
