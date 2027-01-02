//! Every operator on the GPU against the CPU, for shapes, types and offsets
//! that the dense kernels do not cover.
#![cfg(any(target_os = "linux", te_rocm))]

use tensor_engine_core::{
    BufferView, DType, Encoding, ErrorCode, MutableBufferView, Q8Block, TensorBatch,
    TensorBatchOutput, TensorDescriptor, TensorError,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{DeviceSession, execute};

const BUDGET: usize = 1 << 28;

const CONVERTED: &str =
    "(graph (per_row x Float32) (shared w Int8) (output (matmul x (dequantize w))))";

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
    /// Steps with the fusion of expressions.
    fused_steps: usize,
}

fn run(
    device: Option<&mut Device>,
    graph: &str,
    rows: usize,
    inputs: &[Input],
    fuse: bool,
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
    let mut fused_steps = 0;
    match device {
        Some(device) => {
            // Once queued, and once step by step to see where each step runs.
            DeviceSession::new(device).execute(&resolved, &inputs, &[], &mut outputs, BUDGET)?;
            let cones = Cones::new(&graph);
            let mut session = DeviceSession::new(device);
            session.set_profiling(true);
            session.execute(&resolved, &inputs, &[], &mut outputs, BUDGET)?;
            on_device = session.profile().iter().map(|op| op.on_device).collect();
            if fuse {
                session.set_fusion(Expressions::new(&cones));
                session.execute(&resolved, &inputs, &[], &mut outputs, BUDGET)?;
                fused_steps = session.profile().len();
            }
        }
        None => execute(&resolved, &inputs, &mut outputs)?,
    }
    drop(outputs);
    let types = descriptors.iter().map(|ty| ty.dtype).collect();
    Ok(Outcome {
        data,
        types,
        on_device,
        fused_steps,
    })
}

fn check(device: &mut Device, graph: &str, rows: usize, inputs: &[Input]) {
    compare(device, graph, rows, inputs, false);
    compare(device, graph, rows, inputs, true);
}

/// Returns the number of steps with fusion.
fn compare(device: &mut Device, graph: &str, rows: usize, inputs: &[Input], fuse: bool) -> usize {
    let cpu = run(None, graph, rows, inputs, false).unwrap();
    let gpu = run(Some(device), graph, rows, inputs, fuse).unwrap();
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
    gpu.fused_steps
}

#[test]
#[ignore = "needs a CUDA GPU"]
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

        let two = "(graph (per_row x Float32) (per_row y Float32) (output (matmul x y)))";
        for (a, b) in [
            (&[4, 2, 3, 16][..], &[4, 1, 16, 9][..]),
            (&[3, 16], &[5, 16, 2]),
            (&[5, 1, 16], &[16, 2]),
            // cuBLAS: one matrix, one on a side, a batch, and several calls.
            (&[65, 33], &[33, 70]),
            (&[1, 300], &[300, 1]),
            (&[3, 40, 65], &[65, 70]),
            (&[40, 65], &[3, 65, 70]),
            (&[3, 40, 65], &[3, 65, 70]),
            (&[2, 1, 3, 256, 128], &[1, 2, 3, 128, 192]),
            // Several calls would be slower.
            (&[2, 1, 40, 65], &[1, 3, 65, 70]),
        ] {
            check(device, two, rows, &[x(a), x(b)]);
        }
        let sliced = "(graph (per_row x Float32) (per_row y Float32)
            (output (matmul (slice x 0 1 2) (slice y 0 2 2))))";
        check(device, sliced, rows, &[x(&[4, 40, 65]), x(&[5, 65, 70])]);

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
        // Int8 weights: an embedding, and products with and without a tail.
        let embedding = "(graph (shared x Int8) (per_row i UInt32)
            (output (transpose (dequantize (gather x i 1)) 1 0)))";
        let inputs = [Input::i8(&[7, 11]), Input::u32(&[5], rows, 11)];
        check(device, embedding, rows, &inputs);
        let product = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
        for (k, m) in [(1, 1), (32, 33), (65, 40), (1024, 100), (300, 31)] {
            check(device, product, rows, &[x(&[3, k]), Input::i8(&[k, m])]);
            check(device, product, rows, &[x(&[k]), Input::i8(&[k, m])]);
        }
        // The same weights as Float32, which round nothing.
        for (k, m) in [(1, 1), (32, 33), (65, 40), (1024, 100), (300, 31)] {
            check(device, CONVERTED, rows, &[x(&[3, k]), Input::i8(&[k, m])]);
            check(device, CONVERTED, rows, &[x(&[k]), Input::i8(&[k, m])]);
            let inputs = [x(&[2, 1, 3, k]), Input::i8(&[4, k, m])];
            check(device, CONVERTED, rows, &inputs);
        }
        let product = product.replace("Int8", "Q8_0");
        for (k, m) in [(32, 33), (320, 40)] {
            check(device, &product, rows, &[x(&[3, k]), Input::q8(&[k, m])]);
        }
    }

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
    check(device, &selected.replace("Int8", "Q8_0"), 1, &inputs);

    // More rows than a tile, or than a grid has tiles.
    for (rows, k, m) in [
        (130, 70, 33),
        (64, 32, 32),
        (70000, 4, 2),
        (5_000_000, 1, 1),
    ] {
        let inputs = [Input::f32(&[k], rows, false), Input::i8(&[k, m])];
        check(device, CONVERTED, rows, &inputs);
    }
    let inputs = [Input::f32(&[70000, 1, 4], 1, false), Input::i8(&[4, 2])];
    check(device, CONVERTED, 1, &inputs);

    let converted = selected.replace("(gather w i 0)", "(dequantize (gather w i 0))");
    for (choices, k, m) in [(1, 32, 64), (3, 65, 33), (3, 1024, 512)] {
        let inputs = [
            Input::f32(&[2, choices, 1, k], 1, false),
            Input::i8(&[4, k, m]),
            Input::u32(&[2, 3], 1, 4),
        ];
        check(device, &converted, 1, &inputs);
    }

    // The last warp tile has one live row. The final block also has idle warps.
    let product = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
    let inputs = [Input::f32(&[96], 17, false), Input::i8(&[96, 160])];
    check(device, product, 17, &inputs);

    // More rows than a grid has blocks.
    let product = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
    let inputs = [Input::f32(&[4], 70000, false), Input::i8(&[4, 2])];
    check(device, product, 70000, &inputs);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn converted_matrices_are_selected_in_place() {
    let device = &mut Device::new().unwrap();
    let graph = |matrices: &str| {
        format!(
            "(graph (per_row x Float32) (shared w Int8) (per_row i UInt32)
            (output (matmul x (dequantize {matrices}))))"
        )
    };
    let (direct, flat) = (
        graph("(gather w i 0)"),
        graph("(reshape (gather w i 0) _ 65 70)"),
    );
    // One and several rows of the left operand and of the batch, and more
    // products than a grid has blocks.
    for (graph, x, bank, ids, rows) in [
        (&direct, &[2, 1, 1, 65][..], [4, 65, 33], &[2, 3][..], 1),
        (&direct, &[2, 3, 1, 65], [4, 65, 33], &[2, 3], 5),
        (&direct, &[64, 1, 1, 65], [32, 65, 70], &[64, 8], 1),
        (&direct, &[64, 8, 1, 65], [32, 65, 70], &[64, 8], 1),
        (&direct, &[3, 1, 65], [7, 65, 33], &[3], 100),
        (&direct, &[300, 1, 64], [1, 64, 32], &[300], 1),
        (&direct, &[6, 70, 40], [4, 40, 33], &[6], 1),
        (&direct, &[70, 40], [4, 40, 33], &[2, 3], 2),
        (&direct, &[70000, 1, 3], [70000, 3, 2], &[70000], 1),
        (&direct, &[70000, 2, 3], [5, 3, 2], &[70000], 1),
        (&flat, &[512, 1, 65], [32, 65, 70], &[64, 8], 1),
        (&flat, &[6, 2, 65], [32, 65, 70], &[2, 3], 1),
    ] {
        let inputs = [
            Input::f32(x, rows, false),
            Input::i8(&bank),
            Input::u32(ids, rows, bank[0] as u32),
        ];
        check(device, graph, rows, &inputs);
        // The product is the only step.
        let outcome = run(Some(device), graph, rows, &inputs, false).unwrap();
        assert_eq!(outcome.on_device, [true], "{x:?} {ids:?} {rows}");
    }

    // Something else reads the selected matrices.
    let read = "(graph (per_row x Float32) (shared w Int8) (per_row i UInt32)
        (let* ((g (dequantize (gather w i 0)))) (output (matmul x g) (exp g))))";
    let inputs = [
        Input::f32(&[3, 1, 8], 1, false),
        Input::i8(&[4, 8, 5]),
        Input::u32(&[3], 1, 4),
    ];
    check(device, read, 1, &inputs);

    // One index is out of range.
    for (x, ids) in [
        (&[3, 1, 8][..], &[3][..]),
        (&[3, 9, 8], &[3]),
        (&[200, 1, 8], &[200]),
    ] {
        let mut inputs = [
            Input::f32(x, 1, false),
            Input::i8(&[4, 8, 5]),
            Input::u32(ids, 1, 4),
        ];
        *ids_of(&mut inputs[2]).last_mut().unwrap() = 4;
        let error = run(Some(device), &direct, 1, &inputs, false).err().unwrap();
        assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
        *ids_of(&mut inputs[2]).last_mut().unwrap() = 3;
        check(device, &direct, 1, &inputs);
    }
}

fn ids_of(input: &mut Input) -> &mut Vec<u32> {
    match &mut input.data {
        Data::U32(ids) => ids,
        _ => unreachable!(),
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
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
#[ignore = "needs a CUDA GPU"]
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
#[ignore = "needs a CUDA GPU"]
fn an_invalid_index_fails_once() {
    let mut device = Device::new().unwrap();
    let graph = "(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))";
    let inputs = |limit| [Input::f32(&[4, 5], 1, false), Input::u32(&[6], 1, limit)];
    let error = run(Some(&mut device), graph, 1, &inputs(1000), true)
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
    check(&mut device, graph, 1, &inputs(4));
}

/// Warps, blocks, and several blocks for each line. The reference has double
/// precision, because the results of long lines are small.
#[test]
#[ignore = "needs a CUDA GPU"]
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
        (9, 127),
        (9, 128),
        (9, 129),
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
            let result = run(Some(&mut device), graph, 1, &[input], false).unwrap();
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
#[ignore = "needs a CUDA GPU"]
fn top_k_matches_the_cpu_for_any_values() {
    let mut device = Device::new().unwrap();
    let values: [fn(usize) -> f32; 6] = [
        |_| 1.5,
        |i| i as f32,
        |i| -(i as f32),
        // The largest elements are all in one thread of a block of 256.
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
                compare(&mut device, &graph, 1, &[input], false);
            }
        }
    }
}

/// Threads, warps and blocks add, depending on the number of sums and elements.
#[test]
#[ignore = "needs a CUDA GPU"]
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

/// Each graph becomes the given number of steps.
#[test]
#[ignore = "needs a CUDA GPU"]
fn chains_of_operations_are_fused() {
    let mut device = Device::new().unwrap();
    let x = |shape: &[usize]| Input::f32(shape, 1, false);
    let mut steps = |inputs: &str, body: &str, shapes: &[&[usize]]| {
        let graph = format!("(graph {inputs} {body})");
        let inputs: Vec<_> = shapes.iter().map(|shape| x(shape)).collect();
        compare(&mut device, &graph, 1, &inputs, true)
    };
    let (one, two) = (
        "(per_row x Float32)",
        "(per_row x Float32) (per_row y Float32)",
    );

    // Root mean square normalization: the sum, and the rest.
    let norm = "(let* ((s (mul (reduce_sum (mul x x) 1) 0.01))
        (r (reciprocal (sqrt (add s 0.001))))) (output (mul (mul x r) y)))";
    assert_eq!(steps(two, norm, &[&[5, 100], &[100]]), 2);
    // A gate that is used twice in the same expression.
    let gate = "(let* ((g (mul x 0.5)))
        (output (mul (mul g (reciprocal (add (exp (mul g -1.0)) 1.0))) y)))";
    assert_eq!(steps(two, gate, &[&[3, 1, 40], &[3, 4, 40]]), 1);
    // Rotation of pairs, through views of a transposed product.
    let rotate = "(let* ((h (transpose (reshape (mul x 0.5) (size 0) 2 4 6) 1 2 0 3))
        (p (reshape h (size 0) (size 1) (size 2) 3 2))
        (a (slice p 4 0 1)) (b (slice p 4 1 1))
        (c (reshape y (size 0) 3 1)) (m (mul c -1.0)))
        (output (reshape (concat (add (mul a c) (mul b m)) (add (mul b c) (mul a c)) 4)
            (size 0) (size 1) (size 2) _)))";
    assert_eq!(steps(two, rotate, &[&[7, 48], &[7, 3]]), 1);
    // Nested parts, also on different axes and behind a transpose.
    let join = "(let* ((a (concat x (mul x 2.0) 0)) (b (concat a (exp x) 0))
        (c (concat y b 1))) (output (transpose c 1 0 2)))";
    assert_eq!(steps(two, join, &[&[2, 3, 4], &[6, 5, 4]]), 1);
    let cut = "(let* ((c (concat x (mul x 2.0) 1))) (output (slice (transpose c 1 0) 0 2 3)))";
    assert_eq!(steps(one, cut, &[&[5, 4]]), 1);

    // A value that something else reads stays a step of its own.
    let shared = "(let* ((a (exp x))) (output (mul a 2.0) (softmax a)))";
    assert_eq!(steps(one, shared, &[&[4, 9]]), 3);
    // More operations than fit in one expression.
    let mut chain = String::from("(let* ((v0 (add (mul x x) 1.0))");
    for i in 0..60 {
        chain += &format!(" (v{} (sqrt (add (mul v{i} v{i}) 1.{i:02})))", i + 1);
    }
    chain += ") (output v60))";
    let count = steps(one, &chain, &[&[3, 7]]);
    assert!((2..60).contains(&count), "{count} steps");
}

/// With little memory, values move to the host and back, also those that the
/// caller keeps on the device.
#[test]
#[ignore = "needs a CUDA GPU"]
fn resident_values_survive_any_budget() {
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32) (shared w Float32)
        (let* ((a (matmul x w)) (b (add a y)) (c (transpose (mul b b) 1 0)))
        (output c (slice b 0 1 1) (softmax (mul y 2.0)) (reshape b _))))"
        .parse()
        .unwrap();
    let inputs = [
        Input::f32(&[4, 8], 1, false),
        Input::f32(&[4, 16], 1, false),
        Input::f32(&[8, 16], 1, true),
    ];
    let batches: Vec<_> = inputs.iter().map(|input| input.batch(1)).collect();
    let types: Vec<_> = batches.iter().map(|x| x.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let mut device = Device::new().unwrap();
    let cones = Cones::new(&graph);
    let y = tensor_engine_runtime::Device::upload(&mut device, batches[1].data).unwrap();
    let on_device = [None, Some(std::sync::Arc::new(y)), None];
    // The data of an input on the device is not used.
    let mut without_y = batches.clone();
    without_y[1].data = BufferView::from_slice::<f32>(&[]);

    let mut data = vec![0f32; 64 + 16 + 64 + 64];
    let mut rest = data.as_mut_slice();
    let mut outputs: Vec<_> = resolved
        .output_descriptors()
        .iter()
        .map(|ty| {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(ty.byte_size(1).unwrap() / 4);
            rest = tail;
            TensorBatchOutput {
                descriptor: ty.clone(),
                data: MutableBufferView::from_slice(part),
                rows: 1,
            }
        })
        .collect();
    execute(&resolved, &batches, &mut outputs).unwrap();
    drop(outputs);
    for budget in [1 << 20, 1500, 1100, 700, 300, 1] {
        let mut session = DeviceSession::new(&mut device);
        session.set_fusion(Expressions::new(&cones));
        let keys = [None, None, Some([1; 16])];
        for _ in 0..2 {
            let results = session
                .execute_resident(&resolved, &without_y, &on_device, &keys, budget)
                .unwrap();
            let results: Vec<_> = results
                .iter()
                .zip(resolved.output_descriptors())
                .map(|(buffer, ty)| {
                    let mut data = vec![0u8; ty.byte_size(1).unwrap()];
                    buffer.read(&mut data).unwrap();
                    let words = data.as_chunks::<4>().0.iter();
                    words.map(|&x| f32::from_ne_bytes(x)).collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(results.iter().flatten().count(), 64 + 16 + 64 + 64);
            for (x, y) in data.iter().zip(results.iter().flatten()) {
                assert!((x - y).abs() <= 1e-5 * x.abs().max(1.), "{budget}: {x} {y}");
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn fused_rows_keep_their_own_offsets_and_share_constants() {
    let mut device = Device::new().unwrap();
    for rows in [2, 7, 129] {
        // A constant-only concat part has no leaf address to copy from.
        let graph =
            "(graph (per_row x Float32) (output (concat x (reshape (scalar Float32 1) 1) 0)))";
        assert_eq!(
            compare(
                &mut device,
                graph,
                rows,
                &[Input::f32(&[3], rows, false)],
                true
            ),
            1
        );
        for width in [17, 64, 127, 128, 257] {
            let graph = "(graph (per_row x Float32) (shared b Float32) (output (reduce_sum (mul (add x b) x) 1)))";
            let inputs = [
                Input::f32(&[3, width], rows, false),
                Input::f32(&[width], rows, true),
            ];
            assert_eq!(compare(&mut device, graph, rows, &inputs, true), 1);
        }
        let graph =
            "(graph (per_row x Float32) (output (concat (slice (exp x) 0 1 2) (mul x x) 0)))";
        assert_eq!(
            compare(
                &mut device,
                graph,
                rows,
                &[Input::f32(&[5, 7], rows, false)],
                true
            ),
            1
        );
        let graph = "(graph (per_row x Float32) (per_row b Float32) (output (sqrt (mul (add x b) (add x b)))))";
        let inputs = [
            Input::f32(&[2, 1, 2, 1, 2, 1, 2, 7], rows, false),
            Input::f32(&[7], rows, true),
        ];
        assert_eq!(compare(&mut device, graph, rows, &inputs, true), 1);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn batch_fusion_checks_all_rows_against_budget() {
    let graph: Graph = "(graph (per_row x Float32) (shared b Float32) (output (exp (add x b))))"
        .parse()
        .unwrap();
    let rows = 7;
    let values = [Input::f32(&[5], rows, false), Input::f32(&[5], rows, true)];
    let inputs = values.each_ref().map(|x| x.batch(rows));
    let resolved = graph
        .resolve(&inputs.each_ref().map(|v| v.descriptor.clone()))
        .unwrap();
    let mut device = Device::new().unwrap();
    let cones = Cones::new(&graph);
    let mut s = DeviceSession::new(&mut device);
    s.set_fusion(Expressions::new(&cones));
    s.set_profiling(true);
    let budget = 4 * 5 * (rows * 2 + 1);
    let mut actual = vec![0f32; 5 * rows];
    let mut reference = actual.clone();
    let desc = inputs[0].descriptor.clone();
    execute(
        &resolved,
        &inputs,
        &mut [TensorBatchOutput {
            descriptor: desc.clone(),
            rows,
            data: MutableBufferView::from_slice(&mut reference),
        }],
    )
    .unwrap();
    for (limit, expected) in [(budget - 1, false), (budget, true)] {
        s.execute(
            &resolved,
            &inputs,
            &[],
            &mut [TensorBatchOutput {
                descriptor: desc.clone(),
                rows,
                data: MutableBufferView::from_slice(&mut actual),
            }],
            limit,
        )
        .unwrap();
        assert_eq!(s.profile().iter().any(|op| op.fused.is_some()), expected);
        assert!(s.resources().peak_bytes <= limit);
        for (a, b) in actual.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn projection_epilogues_respect_shapes_and_readers() {
    let mut device = Device::new().unwrap();
    for (rows, k, n, inner, expected) in [
        (1, 17, 35, 1, 1),
        (8, 127, 65, 1, 1),
        (9, 17, 35, 1, 1),
        (23, 31, 67, 3, 1),
        (64, 127, 65, 1, 2),
    ] {
        let x = if inner == 1 { vec![k] } else { vec![inner, k] };
        let inputs = [
            Input::f32(&x, rows, false),
            Input::f32(&[k, n], rows, true),
            Input::f32(&[n], rows, true),
        ];
        for body in ["s", "(mul s z)", "(mul z z)"] {
            let graph = format!(
                "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
                (let* ((z (add b (matmul x w))) (s (reciprocal (add 1.0 (exp (mul -1.0 z))))))
                (output {body})))"
            );
            assert_eq!(compare(&mut device, &graph, rows, &inputs, true), expected);
        }
    }
    let inputs = [
        Input::f32(&[7], 3, false),
        Input::f32(&[7, 13], 3, true),
        Input::f32(&[13], 3, true),
    ];
    let graph = "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
        (let* ((y (matmul x w)) (z (add y b))) (output y (mul z z))))";
    assert_eq!(compare(&mut device, graph, 3, &inputs, true), 2);
    let inputs = [
        Input::f32(&[7], 3, false),
        Input::f32(&[7, 13], 3, true),
        Input::f32(&[13], 3, false),
    ];
    let graph = "(graph (per_row x Float32) (shared w Float32) (per_row b Float32)
        (let* ((z (add (matmul x w) b))) (output (mul z z))))";
    assert_eq!(compare(&mut device, graph, 3, &inputs, true), 2);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn discover_projection_and_expressions_in_graph_order() {
    let graph: Graph = "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
        (let* ((p (add (matmul x w) b)) (a (mul p p))
               (z (add x x)) (r (reduce_sum (mul z z) 0)) (s (exp (mul z -1.0))))
         (output s a r z)))"
        .parse()
        .unwrap();
    let mut device = Device::new().unwrap();
    let cones = Cones::new(&graph);
    let mut session = DeviceSession::new(&mut device);
    session.set_fusion(Expressions::new(&cones));
    for rows in [1, 64] {
        let data = [
            Input::f32(&[127], rows, false),
            Input::f32(&[127, 65], rows, true),
            Input::f32(&[65], rows, true),
        ];
        let inputs = data.each_ref().map(|v| v.batch(rows));
        let resolved = graph
            .resolve(&inputs.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let candidates = session
            .fusion_candidates(&resolved, &inputs, rows, BUDGET)
            .unwrap();
        let outputs = graph.outputs();
        assert_eq!(
            candidates.iter().map(|c| c.root).collect::<Vec<_>>(),
            [outputs[1], outputs[2], outputs[0]]
        );
        assert_eq!(candidates[0].name, "MatMulBiasActivation");
        assert_eq!(candidates[0].default_fused, rows == 1);
        assert!(
            candidates[1..]
                .iter()
                .all(|c| c.name == "Expression" && c.default_fused)
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn queued_graph_inputs_reuse_staging_across_sizes() {
    use tensor_engine_runtime::Device as Backend;
    let mut d = Device::new().unwrap();
    let mut pending = Vec::new();
    for (i, n) in [
        2048, 1, 4096, 4097, 16384, 16383, 16385, 32767, 32768, 32769, 0, 31, 2048,
    ]
    .into_iter()
    .enumerate()
    {
        let mut data = vec![(i + 1) as i8; n];
        let buffer = d.enqueue_input(BufferView::from_slice(&data)).unwrap();
        data.fill(0);
        pending.push((i, n, buffer));
    }
    for (i, n, buffer) in pending.into_iter().rev() {
        let mut output = vec![0; n];
        d.download(&buffer, &mut output).unwrap();
        assert_eq!(output, vec![(i + 1) as u8; n]);
    }
    d.finish().unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn graph_readback_reuses_prefixes_and_preserves_output_bounds() {
    use tensor_engine_runtime::Device as Backend;
    let mut device = Device::new().unwrap();
    for n in [
        32767, 32768, 32769, 65535, 65536, 524287, 524288, 524289, 1048576, 131073, 1048575,
        1048577, 65537,
    ] {
        let data: Vec<u8> = (0..n).map(|i| (i ^ n ^ (i >> 18)) as u8).collect();
        let input: Vec<i8> = data.iter().map(|&x| x as i8).collect();
        let buffer = Backend::upload(&mut device, BufferView::from_slice(&input)).unwrap();
        let mut out = vec![0xaa; n + 2];
        device.download(&buffer, &mut out[1..=n]).unwrap();
        assert_eq!(&out[1..=n], data);
        assert_eq!((out[0], out[n + 1]), (0xaa, 0xaa));
        assert!(device.download(&buffer, &mut out[..n - 1]).is_err());
    }
}

/// Lines for threads and blocks, sorted ones, and special values.
#[test]
#[ignore = "needs a CUDA GPU"]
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

#[test]
#[ignore = "needs a CUDA GPU"]
fn gated_short_sums_match_the_cpu() {
    let mut device = Device::new().unwrap();
    for k in [1, 4, 7, 31, 32] {
        let x = || Input::f32(&[k, 257], 1, false);
        let b = || Input::f32(&[257], 1, false);
        let pair = "(per_row x Float32) (per_row y Float32)";
        let dot = "(reduce_sum (mul x y) 0)";
        let gate = "(mul s (reciprocal (add 1.25 (exp (mul s -0.75)))))";
        let simple = format!("(graph {pair} (let* ((s {dot})) (output {gate})))");
        let residual = format!(
            "(graph (per_row a Float32) (per_row b Float32) {pair}
            (let* ((s {dot})) (output (add (add a b) {gate}))))"
        );
        let scaled = format!(
            "(graph {pair} (output (mul (reduce_sum
            (mul x (reciprocal (add 1.25 (exp (mul y -0.75))))) 0) 0.5)))"
        );
        check(&mut device, &simple, 1, &[x(), x()]);
        check(&mut device, &residual, 1, &[b(), b(), x(), x()]);
        check(&mut device, &scaled, 1, &[x(), x()]);
    }
}
