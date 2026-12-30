//! Conversions between element types, and operators that move elements of any
//! type.

use tensor_engine_core::{
    BufferView, DType, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::execute;

const TYPES: [DType; 5] = [
    DType::Float32,
    DType::Float64,
    DType::UInt32,
    DType::Int8,
    DType::UInt8,
];

/// Numbers that every type has, or that are at or beyond the limits of some.
const NUMBERS: [f64; 24] = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    0.99,
    -0.99,
    1.0,
    -1.0,
    2.5,
    126.9,
    127.0,
    128.0,
    -128.0,
    -129.0,
    255.0,
    255.9,
    256.0,
    16_777_217.0,
    4_294_967_295.0,
    4_294_967_296.0,
    1e300,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

/// The limits of `convert`, written without its implementation.
fn converted(x: f64, to: DType) -> f64 {
    let integer = |low: f64, high: f64| {
        if x.is_nan() {
            0.0
        } else {
            x.trunc().max(low).min(high) + 0.0
        }
    };
    match to {
        DType::Float32 => f64::from(x as f32),
        DType::UInt32 => integer(0.0, 4_294_967_295.0),
        DType::Int8 => integer(-128.0, 127.0),
        DType::UInt8 => integer(0.0, 255.0),
        _ => x,
    }
}

/// Little-endian elements of numbers that the type has.
fn encode(numbers: &[f64], dtype: DType) -> Vec<u8> {
    let bytes = |x: f64| match dtype {
        DType::Float32 => (x as f32).to_ne_bytes().to_vec(),
        DType::Float64 => x.to_ne_bytes().to_vec(),
        DType::UInt32 => (x as u32).to_ne_bytes().to_vec(),
        DType::Int8 => (x as i8).to_ne_bytes().to_vec(),
        _ => vec![x as u8],
    };
    numbers.iter().flat_map(|&x| bytes(x)).collect()
}

fn aligned<T: Element + Default>(bytes: &[u8]) -> Vec<T> {
    let mut data = vec![T::default(); bytes.len() / size_of::<T>()];
    MutableBufferView::from_slice(&mut data)
        .zeroed_bytes()
        .unwrap()
        .copy_from_slice(bytes);
    data
}

/// The outputs of a graph of `x`, all of which are `Float64`.
fn run(graph: &str, x: &[f64], dtype: DType, shape: &[usize], rows: usize) -> Vec<Vec<f64>> {
    let graph: Graph = graph.parse().unwrap();
    // Aligned for every type.
    let bytes = encode(x, dtype);
    let (f32s, f64s, u32s, i8s, u8s);
    let data = match dtype {
        DType::Float32 => {
            f32s = aligned::<f32>(&bytes);
            BufferView::from_slice(&f32s)
        }
        DType::Float64 => {
            f64s = aligned::<f64>(&bytes);
            BufferView::from_slice(&f64s)
        }
        DType::UInt32 => {
            u32s = aligned::<u32>(&bytes);
            BufferView::from_slice(&u32s)
        }
        DType::Int8 => {
            i8s = aligned::<i8>(&bytes);
            BufferView::from_slice(&i8s)
        }
        _ => {
            u8s = aligned::<u8>(&bytes);
            BufferView::from_slice(&u8s)
        }
    };
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(dtype, shape),
        data,
        rows,
        is_constant: false,
    };
    let resolved = graph
        .resolve(std::slice::from_ref(&input.descriptor))
        .unwrap();
    let types = resolved.output_descriptors();
    let mut data: Vec<_> = types
        .iter()
        .map(|ty| {
            assert_eq!(ty.dtype, DType::Float64);
            vec![0f64; ty.byte_size(rows).unwrap() / 8]
        })
        .collect();
    let mut outputs: Vec<_> = types
        .iter()
        .zip(&mut data)
        .map(|(ty, data)| TensorBatchOutput {
            descriptor: ty.clone(),
            data: MutableBufferView::from_slice(data),
            rows,
        })
        .collect();
    execute(&resolved, &[input], &mut outputs).unwrap();
    drop(outputs);
    data
}

fn assert_same(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (x, y) in actual.iter().zip(expected) {
        assert!(
            x == y || x.is_nan() && y.is_nan(),
            "{context}: {x}, not {y}"
        );
    }
}

#[test]
fn every_pair_of_types_converts() {
    for from in TYPES {
        let x = NUMBERS.map(|x| converted(x, from));
        for to in TYPES {
            let graph = format!(
                "(graph (per_row x {from:?}) (output (convert (convert x {to:?}) Float64)))"
            );
            let expected = x.map(|x| converted(x, to));
            for (shape, rows) in [(&[24][..], 1), (&[2, 4], 3)] {
                let results = run(&graph, &x, from, shape, rows);
                assert_same(&results[0], &expected, &format!("{from:?} to {to:?}"));
            }
        }
    }
}

/// Moving elements and converting them can be done in any order.
#[test]
fn every_type_can_be_moved() {
    let moves = [
        "(slice x 0 1 2)",
        "(slice x 2 1 1)",
        "(reshape x 5 _)",
        "(transpose x 2 0 1)",
        "(concat x x 0)",
        "(concat (slice x 2 0 1) x 2)",
        "(transpose (concat x x 1) 1 0 2)",
        "(gather x (convert (slice (convert x UInt32) 0 0 1) UInt32) 1)",
        "(reshape (transpose (slice x 1 1 3) 1 2 0) _)",
    ];
    // Small enough to be positions on axis 1.
    let x: Vec<_> = (0..3 * 5 * 3 * 2).map(|i| f64::from(i * 7 % 5)).collect();
    for dtype in TYPES {
        for body in moves {
            let after = body.replace("(convert (slice (convert x UInt32) 0 0 1) UInt32)", "i");
            let first = after.replace('x', "y");
            let graph = format!(
                "(graph (per_row x {dtype:?})
                    (let* ((y (convert x Float64)) (i (convert (slice x 0 0 1) UInt32)))
                        (output (convert {after} Float64) (add {first} 0.0))))"
            );
            let results = run(&graph, &x, dtype, &[3, 5, 3], 2);
            assert_same(&results[0], &results[1], &format!("{body} of {dtype:?}"));
        }
    }
}

/// With `convert`, operators that calculate work for every type.
#[test]
fn every_type_can_be_used_in_calculations() {
    let x: Vec<_> = (0..24).map(|i| f64::from(i * 11 % 101)).collect();
    let body = "(reduce_sum (mul (convert x Float64) 0.5) 1)";
    for dtype in TYPES {
        let graph = format!("(graph (per_row x {dtype:?}) (output {body}))");
        let results = run(&graph, &x, dtype, &[2, 4], 3);
        let expected: Vec<_> = x.chunks(4).map(|x| x.iter().sum::<f64>() / 2.0).collect();
        assert_same(&results[0], &expected, &format!("{dtype:?}"));
    }
}
