//! Every operator on the GPU against the CPU, for shapes, types and offsets
//! that the dense kernels do not cover.
#![cfg(target_os = "linux")]

use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, Q8Block, TensorBatch, TensorBatchOutput,
    TensorDescriptor, TensorError,
};
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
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
            Data::Q8(data) => (DType::Q8_0, BufferView::from_slice(data)),
        };
        TensorBatch {
            descriptor: TensorDescriptor::new(dtype, self.shape.as_slice()),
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
        ] {
            check(device, two, rows, &[x(a), x(b)]);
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

    // More rows than a grid has blocks.
    let product = "(graph (per_row x Float32) (shared w Int8) (output (matmul x w)))";
    let inputs = [Input::f32(&[4], 70000, false), Input::i8(&[4, 2])];
    check(device, product, 70000, &inputs);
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
    let error = run(Some(&mut device), graph, 1, &inputs(1000))
        .err()
        .unwrap();
    assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
    check(&mut device, graph, 1, &inputs(4));
}
