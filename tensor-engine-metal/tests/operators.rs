//! Every operator on the GPU against the CPU.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MutableBufferView, Q8Block, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

const BUDGET: usize = 1 << 28;

enum Data {
    F32(Vec<f32>),
    I8(Vec<i8>),
    U32(Vec<u32>),
    Q8(Vec<Q8Block>),
}

struct Input {
    shape: Vec<usize>,
    data: Data,
    shared: bool,
}

impl Input {
    fn stored(shape: &[usize], rows: usize, shared: bool) -> usize {
        shape.iter().product::<usize>() * if shared { 1 } else { rows }
    }

    fn f32(shape: &[usize], rows: usize, shared: bool) -> Self {
        let data = (0..Self::stored(shape, rows, shared))
            .map(|i| ((i * 7919 + 13) % 1009) as f32 / 300. - 1.5)
            .collect();
        Self {
            shape: shape.to_vec(),
            data: Data::F32(data),
            shared,
        }
    }

    fn i8(shape: &[usize]) -> Self {
        let data = (0..shape.iter().product::<usize>())
            .map(|i| ((i * 7919 + 13) % 255) as u8 as i8)
            .map(|x| x.max(-127))
            .collect();
        Self {
            shape: shape.to_vec(),
            data: Data::I8(data),
            shared: true,
        }
    }

    fn q8(shape: &[usize]) -> Self {
        let blocks = shape.iter().product::<usize>() / 32;
        let data = (0..blocks)
            .map(|i| Q8Block {
                // Half-precision numbers from 0.5 up to 1.
                scale: (0x3800 + (i * 37 % 1024) as u16).to_le_bytes(),
                values: std::array::from_fn(|j| ((i * 31 + j * 17) % 255) as u8 as i8),
            })
            .collect();
        Self {
            shape: shape.to_vec(),
            data: Data::Q8(data),
            shared: true,
        }
    }

    fn u32(shape: &[usize], rows: usize, limit: u32) -> Self {
        let data = (0..Self::stored(shape, rows, false) as u32)
            .map(|i| (i * 7919 + 13) % limit)
            .collect();
        Self {
            shape: shape.to_vec(),
            data: Data::U32(data),
            shared: false,
        }
    }

    fn batch(&self, rows: usize) -> TensorBatch<'_> {
        let (dtype, data) = match &self.data {
            Data::F32(data) => (DType::Float32, BufferView::from_slice(data)),
            Data::I8(data) => (DType::Int8, BufferView::from_slice(data)),
            Data::U32(data) => (DType::UInt32, BufferView::from_slice(data)),
            Data::Q8(data) => (DType::Float32, BufferView::from_slice(data)),
        };
        let encoding = match self.data {
            Data::Q8(_) => Encoding::Q8_0,
            _ => Encoding::Plain,
        };
        TensorBatch {
            descriptor: TensorDescriptor::encoded(dtype, encoding, self.shape.as_slice()),
            data,
            rows,
            is_constant: self.shared,
        }
    }
}

struct Outcome {
    /// The outputs as 32-bit words.
    data: Vec<Vec<u32>>,
    types: Vec<DType>,
    /// For each step.
    on_device: Vec<bool>,
}

fn run(
    device: Option<&mut Device>,
    graph: &str,
    rows: usize,
    inputs: &[Input],
) -> Result<Outcome, TensorError> {
    let graph: Graph = graph.parse().unwrap();
    let inputs: Vec<_> = inputs.iter().map(|input| input.batch(rows)).collect();
    let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let descriptors = resolved.output_descriptors();
    let mut data: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![0u32; ty.byte_size(rows).unwrap() / 4])
        .collect();
    let mut outputs: Vec<_> = descriptors
        .iter()
        .zip(&mut data)
        .map(|(ty, data)| TensorBatchOutput {
            descriptor: ty.clone(),
            data: {
                let bytes = size_of_val(data.as_slice());
                // SAFETY: the vector outlives the output, and any bits are a
                // valid element of the 32-bit types.
                unsafe { MutableBufferView::from_raw_parts(data.as_mut_ptr().cast(), bytes) }
            },
            rows,
        })
        .collect();
    let mut on_device = Vec::new();
    match device {
        Some(device) => {
            // Once queued, and once step by step to see where each step runs.
            DeviceSession::new(device).execute(&resolved, &inputs, &[], &mut outputs, BUDGET)?;
            let mut session = DeviceSession::new(device);
            session.set_profiling(true);
            session.execute(&resolved, &inputs, &[], &mut outputs, BUDGET)?;
            on_device = session.profile().iter().map(|op| op.on_device).collect();
        }
        None => execute(&resolved, &inputs, &mut outputs)?,
    }
    drop(outputs);
    let types = descriptors.iter().map(|ty| ty.dtype).collect();
    Ok(Outcome {
        data,
        types,
        on_device,
    })
}

fn check(device: &mut Device, graph: &str, rows: usize, inputs: &[Input]) {
    let cpu = run(None, graph, rows, inputs).unwrap();
    let gpu = run(Some(device), graph, rows, inputs).unwrap();
    assert!(
        gpu.on_device.iter().all(|&on_device| on_device),
        "a step ran on the CPU: {graph}"
    );
    for ((expected, actual), dtype) in cpu.data.iter().zip(&gpu.data).zip(cpu.types) {
        // Sums of large terms can leave small results.
        let largest = (expected.iter().map(|&x| f32::from_bits(x).abs()))
            .filter(|x| x.is_finite())
            .fold(1., f32::max);
        for (position, (&x, &y)) in expected.iter().zip(actual).enumerate() {
            let same = x == y
                || dtype == DType::Float32 && {
                    let (x, y) = (f32::from_bits(x), f32::from_bits(y));
                    x.is_nan() && y.is_nan() || (x - y).abs() <= 1e-5 * largest
                };
            assert!(same, "{graph}, {rows} rows, at {position}: {x:#x} {y:#x}");
        }
    }
}

#[test]
fn every_operator_matches_the_cpu() {
    let mut device = Device::new().unwrap();
    let device = &mut device;
    let float = "(per_row x Float32)";
    let on = |body: &str| format!("(graph {float} (output {body}))");
    for rows in [1, 3] {
        let x = |shape: &[usize]| Input::f32(shape, rows, false);
        for shape in [&[2, 3, 4, 5][..], &[6, 1, 7, 4], &[1, 300, 2, 2]] {
            for body in [
                "(transpose x 2 0 3 1)",
                "(transpose x 0 1 3 2)",
                "(slice x 3 1 1)",
                "(slice x 2 1 1)",
                "(reduce_sum x 0)",
                "(reduce_sum x 2)",
                "(reduce_sum x 3)",
                "(softmax x)",
                "(concat x (mul x 2.0) 0)",
                "(concat x (exp x) 2)",
                "(concat (slice x 3 0 1) x 3)",
                "(mul x (reduce_sum x 1))",
                "(add (reduce_sum x 0) (reduce_sum x 3))",
                "(reshape (transpose x 1 0 2 3) (size 1) _)",
                "(top_k_values x 2)",
                "(top_k_indices x 2)",
                "(to_uint32 (mul x 3e9))",
                "(gather x (to_uint32 (abs (slice x 0 0 1))) 3)",
                "(max x 0.5)",
                "(min x (reduce_max x 3))",
                "(less x (exp x))",
                "(equal x (reduce_max x 3))",
                "(add (keep x (less x 0.5)) (keep 2.0 (equal (less x 0.5) 0.0)))",
                "(abs x)",
                "(reduce_max x 0)",
                "(reduce_min x 2)",
                "(reduce_max x 3)",
                "(cumulative_max x)",
                "(cumulative_min x)",
                "(reduce_max (abs (add x 0.1)) 1)",
            ] {
                check(device, &on(body), rows, &[x(shape)]);
            }
        }
        for (len, k) in [(1, 1), (32, 8), (300, 64), (5000, 1)] {
            let graph = on(&format!(
                "(top_k_indices x {k}) (top_k_values x {k}) (softmax x)"
            ));
            check(device, &graph, rows, &[x(&[3, len])]);
        }

        let gather = |axis: usize, kind: &str| {
            format!("(graph {kind} (per_row i UInt32) (output (gather x i {axis})))")
        };
        for axis in 0..3 {
            for shared in [false, true] {
                let kind = if shared { "(shared x Float32)" } else { float };
                let inputs = [
                    Input::f32(&[4, 5, 6], rows, shared),
                    Input::u32(&[2, 3], rows, 4),
                ];
                check(device, &gather(axis, kind), rows, &inputs);
            }
        }
        // An embedding with Int8 weights.
        let embedding = "(graph (shared x Int8) (per_row i UInt32)
            (output (transpose (dequantize (gather x i 1)) 1 0)))";
        let inputs = [Input::i8(&[7, 11]), Input::u32(&[5], rows, 11)];
        check(device, embedding, rows, &inputs);
    }
}

#[test]
fn products_with_8_bit_weights_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let device = &mut device;
    let product = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
    let q8_product = product.replace("Int8", "Q8_0");
    let converted = product.replace("x w", "x (dequantize w)");
    for rows in [1, 3, 40] {
        for (k, m) in [(1, 1), (32, 33), (65, 40), (1024, 100), (300, 31)] {
            for shape in [&[3, k][..], &[k]] {
                let inputs = [Input::f32(shape, rows, false), Input::i8(&[k, m])];
                check(device, product, rows, &inputs);
                check(device, &converted, rows, &inputs);
                // One left operand for all rows.
                let inputs = [Input::f32(shape, rows, true), Input::i8(&[k, m])];
                check(device, &product.replace("per_row", "shared"), 1, &inputs);
            }
        }
        for (k, m) in [(32, 33), (320, 40), (64, 129)] {
            let inputs = [Input::f32(&[3, k], rows, false), Input::q8(&[k, m])];
            check(device, &q8_product, rows, &inputs);
        }
    }

    // A matrix for each row.
    let selected = "(graph (per_row x Float32) (shared w Int8) (per_row i UInt32)
        (output (matmul x (gather w i 0))))";
    for (choices, k, m) in [(1, 32, 64), (3, 65, 33), (3, 1024, 512)] {
        let inputs = [
            Input::f32(&[2, choices, 1, k], 1, false),
            Input::i8(&[4, k, m]),
            Input::u32(&[2, 3], 1, 4),
        ];
        check(device, selected, 1, &inputs);
    }
    let inputs = [
        Input::f32(&[2, 3, 1, 64], 1, false),
        Input::q8(&[4, 64, 33]),
        Input::u32(&[2, 3], 1, 4),
    ];
    let q8_selected = selected.replace("Int8", "Q8_0");
    check(device, &q8_selected, 1, &inputs);

    let inputs = [
        Input::f32(&[2, 3, 1, 64], 1, false),
        Input::q8(&[4, 64, 33]),
        Input::u32(&[2, 3], 1, 1000),
    ];
    let error = run(Some(device), &q8_selected, 1, &inputs).err().unwrap();
    assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
}

/// Values half between two 8-bit numbers.
#[test]
fn ties_round_as_on_the_cpu() {
    let mut device = Device::new().unwrap();
    let graph = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
    for largest in 1..500 {
        let largest = largest as f32 / 7.;
        let mut values: Vec<f32> = (0..32)
            .map(|i| (i as f32 * 4. + 0.5) * (largest / 127.))
            .collect();
        values[31] = largest;
        let x = Input {
            shape: vec![1, 32],
            data: Data::F32(values),
            shared: false,
        };
        // Different weights, so that one different number shows.
        check(&mut device, graph, 1, &[x, Input::i8(&[32, 4])]);
    }
}

#[test]
fn special_values_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let mut x = Input::f32(&[2, 300], 1, false);
    let Data::F32(values) = &mut x.data else {
        unreachable!()
    };
    values[..4].copy_from_slice(&[f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.]);
    // Equal elements keep the order of their positions.
    values[300..].fill(2.5);
    values[310] = f32::NEG_INFINITY;
    let graph = "(graph (per_row x Float32)
        (output (softmax x) (top_k_indices x 64) (top_k_values x 64)))";
    check(&mut device, graph, 1, &[x]);
}

#[test]
fn an_empty_part_can_be_joined() {
    let mut device = Device::new().unwrap();
    let graph = "(graph (per_row x Float32) (per_row y Float32) (output (concat x y 1)))";
    let inputs = [
        Input::f32(&[2, 0, 3], 1, false),
        Input::f32(&[2, 4, 3], 1, false),
    ];
    check(&mut device, graph, 1, &inputs);
}

#[test]
fn an_invalid_index_fails_once() {
    let mut device = Device::new().unwrap();
    let graph = "(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))";
    let inputs = |limit| [Input::f32(&[4, 5], 1, false), Input::u32(&[6], 1, limit)];
    let error = run(Some(&mut device), graph, 1, &inputs(1000))
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
    check(&mut device, graph, 1, &inputs(4));
}

/// SIMD groups, threadgroups, and several threadgroups for each line. The reference has double
/// precision, because the results of long lines are small.
#[test]
fn softmax_of_any_length_is_exact() {
    let mut device = Device::new().unwrap();
    let values: [fn(usize) -> f32; 5] = [
        |i| (i * 7919 % 1000) as f32 / 100.0 - 5.0,
        // Whole parts of a line have no finite element.
        |i| {
            if i % 100_000 == 5 {
                2.0
            } else {
                f32::NEG_INFINITY
            }
        },
        // The parts have very different largest elements.
        |i| i as f32 / 50.0,
        |i| if i == 3 { f32::NAN } else { 1.0 },
        |_| f32::NEG_INFINITY,
    ];
    let graph = "(graph (per_row x Float32) (output (softmax x)))";
    for (lines, len) in [
        (9, 1),
        (9, 33),
        (3, 512),
        (3, 513),
        (2, 8191),
        (3, 8193),
        (63, 8192),
        (1, 300_001),
    ] {
        for value in values {
            let xs: Vec<f32> = (0..lines * len).map(value).collect();
            let input = Input {
                shape: vec![lines, len],
                data: Data::F32(xs.clone()),
                shared: false,
            };
            let result = run(Some(&mut device), graph, 1, &[input]).unwrap();
            assert!(result.on_device.iter().all(|&on_device| on_device));
            for (xs, ys) in xs.chunks(len).zip(result.data[0].chunks(len)) {
                let largest = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp = |&x: &f32| (f64::from(x) - f64::from(largest)).exp();
                let sum: f64 = xs.iter().map(exp).sum();
                for (x, &y) in xs.iter().zip(ys) {
                    let (expected, y) = (exp(x) / sum, f64::from(f32::from_bits(y)));
                    let same = expected.is_nan() && y.is_nan()
                        || (expected - y).abs() <= 1e-5 * expected + 1e-37;
                    assert!(same, "{lines} x {len}: {expected:e} {y:e}");
                }
            }
        }
    }
}

/// Order, ties, and values that defeat the search for few candidates.
#[test]
fn top_k_matches_the_cpu_for_any_values() {
    let mut device = Device::new().unwrap();
    let values: [fn(usize) -> f32; 6] = [
        |_| 1.5,
        |i| i as f32,
        |i| -(i as f32),
        // The largest elements are all in one thread of a threadgroup of 256.
        |i| if i % 256 == 7 { i as f32 } else { -1.0 },
        |i| [0.0, -0.0, f32::NEG_INFINITY, f32::NAN, -f32::NAN][i * 7 % 5],
        |i| {
            if i % 1000 == 3 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        },
    ];
    for shape in [
        &[3, 64][..],
        &[3, 128],
        &[3, 129],
        &[2, 5000],
        &[300, 300],
        &[2100, 200],
        &[300_001],
    ] {
        for value in values {
            for k in [1, 2, 64] {
                let input = Input {
                    shape: shape.to_vec(),
                    data: Data::F32((0..shape.iter().product()).map(value).collect()),
                    shared: false,
                };
                let graph = format!(
                    "(graph (per_row x Float32) (output (top_k_indices x {k}) (top_k_values x {k})))"
                );
                check(&mut device, &graph, 1, &[input]);
            }
        }
    }
}

/// Threads, SIMD groups and threadgroups add, depending on the number of sums and elements.
#[test]
fn sums_of_any_length_match_the_cpu() {
    let mut device = Device::new().unwrap();
    for (shape, axis) in [
        (&[3, 31][..], 1),
        (&[3, 32], 1),
        (&[3, 257], 1),
        (&[3, 2048], 1),
        (&[3, 2049], 1),
        (&[2, 5000, 3], 1),
        (&[1100, 257], 1),
        (&[257, 1100], 0),
        (&[40, 2049], 0),
        (&[33, 2100], 0),
        (&[300_001], 0),
    ] {
        for rows in [1, 3] {
            for value in ["x", "(mul x x)"] {
                let graph =
                    format!("(graph (per_row x Float32) (output (reduce_sum {value} {axis})))");
                let inputs = [Input::f32(shape, rows, false)];
                check(&mut device, &graph, rows, &inputs);
            }
        }
    }
}

/// Lines for threads and blocks, sorted ones, and special values.
#[test]
fn reductions_cumulative_operators_and_sorts_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let values: [fn(usize) -> f32; 3] = [
        |i| ((i * 7919 + 13) % 1009) as f32 / 300. - 1.5,
        |i| [0.5, 2.0, 1.0, f32::NEG_INFINITY, f32::NAN][i * 7 % 5],
        |_| f32::NAN,
    ];
    for shape in [
        &[3, 7][..],
        &[2, 65, 3],
        &[5000, 70],
        &[2, 300],
        &[3, 2048],
        &[1, 100_003],
    ] {
        for value in values {
            let input = || Input {
                shape: shape.to_vec(),
                data: Data::F32((0..shape.iter().product()).map(value).collect()),
                shared: false,
            };
            let (axis, len) = (shape.len() - 1, shape[shape.len() - 1]);
            let mut graph = format!(
                "(graph (per_row x Float32) (output (reduce_max x {axis}) (reduce_min x 0)
                    (cumulative_max x) (cumulative_min x)"
            );
            if len <= 2048 {
                graph += &format!("(top_k_indices x {len}) (top_k_values x {len})");
            }
            graph += "))";
            check(&mut device, &graph, 1, &[input()]);
        }
    }

    // Sums and products of integers are exact.
    for len in [5, 100, 300, 10_000] {
        let input = Input {
            shape: vec![2, len],
            data: Data::F32(
                (0..2 * len)
                    .map(|i| if i % 97 == 3 { 2.0 } else { 1.0 })
                    .collect(),
            ),
            shared: false,
        };
        let graph = "(graph (per_row x Float32)
            (output (cumulative_sum x) (reduce_prod x 1) (reduce_prod x 0)))";
        check(&mut device, graph, 1, &[input]);
    }
}
