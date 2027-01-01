//! Conversions and operators that move elements, for every type that the GPU
//! has, against the CPU.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

const BUDGET: usize = 1 << 28;
const TYPES: [DType; 9] = [
    DType::Float32,
    DType::Int8,
    DType::Int16,
    DType::Int32,
    DType::Int64,
    DType::UInt8,
    DType::UInt16,
    DType::UInt32,
    DType::UInt64,
];

/// 32-bit words for elements of any type. The allocator aligns them for 64 bits.
fn words(count: usize, dtype: DType) -> Vec<u32> {
    let special = [
        0.0,
        -0.5,
        0.99,
        -1.0,
        127.5,
        128.0,
        -128.0,
        -300.0,
        255.9,
        256.0,
        16_777_216.0,
        4_294_967_040.0,
        4_294_967_296.0,
        1e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    match dtype {
        DType::Float32 => (0..count)
            .map(|i| special[i % special.len()].to_bits())
            .collect(),
        // Near the limits, and with bits that a rounding has to drop.
        DType::UInt32 => (0..count as u32)
            .map(|i| [i, 126 + i, 254 + i, 16_777_217 + i, u32::MAX - 127 - i][i as usize % 5])
            .collect(),
        // Of any size, close to 0 and close to the limits.
        DType::Int64 | DType::UInt64 => (0..count as u64)
            .flat_map(|i| {
                let any = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let word = match i % 5 {
                    0 => any,
                    1 => any >> 33,
                    2 => (any as i64 >> 40) as u64,
                    3 => (1 << 63) + i,
                    _ => (1 << 63) - i,
                };
                [word as u32, (word >> 32) as u32]
            })
            .collect(),
        _ => (0..(count * dtype.width()).div_ceil(4) as u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0x80ff_7f01)
            .map(|word| match dtype {
                // Every other one is small.
                DType::Int32 if word % 2 == 0 => (word as i32 >> 20) as u32,
                _ => word,
            })
            .collect(),
    }
}

/// Returns the outputs, where each step ran, and the number of steps with
/// fusion.
fn run(
    device: Option<&mut Device>,
    graph: &Graph,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> (Vec<Vec<u32>>, Vec<bool>, usize) {
    let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let descriptors = resolved.output_descriptors();
    // Bytes after the end must stay as they are.
    let mut data: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![0x5a5a_5a5au32; ty.byte_size(rows).unwrap().div_ceil(4) + 1])
        .collect();
    let mut outputs: Vec<_> = descriptors
        .iter()
        .zip(&mut data)
        .map(|(ty, data)| TensorBatchOutput {
            descriptor: ty.clone(),
            // SAFETY: the vector outlives the output and has at least as many
            // bytes, and any bits are a valid element.
            data: unsafe {
                MutableBufferView::from_raw_parts(
                    data.as_mut_ptr().cast(),
                    ty.byte_size(rows).unwrap(),
                )
            },
            rows,
        })
        .collect();
    let (mut on_device, mut fused) = (Vec::new(), 0);
    match device {
        Some(device) => {
            DeviceSession::new(device)
                .execute(&resolved, inputs, &[], &mut outputs, BUDGET)
                .unwrap();
            let mut session = DeviceSession::new(device);
            session.set_profiling(true);
            session
                .execute(&resolved, inputs, &[], &mut outputs, BUDGET)
                .unwrap();
            on_device = session.profile().iter().map(|op| op.on_device).collect();
            fused = session.profile().len();
        }
        None => execute(&resolved, inputs, &mut outputs).unwrap(),
    }
    drop(outputs);
    (data, on_device, fused)
}

fn check(device: &mut Device, dtype: DType, body: &str) -> usize {
    let graph = format!("(graph (per_row x {dtype:?}) (per_row i UInt32) (output {body}))");
    let graph: Graph = graph.parse().unwrap();
    // An odd number of bytes for the types with 8 bits.
    let shape = [3, 5, 3];
    let mut fused = 0;
    for rows in [1, 3] {
        let x = words(45 * rows, dtype);
        let size = 45 * rows * dtype.width();
        let indices: Vec<_> = (0..4 * rows as u32).map(|i| i * 3 % 5).collect();
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(dtype, shape),
                // SAFETY: the vector has at least as many bytes, and any bits
                // are a valid element.
                data: unsafe { BufferView::from_raw_parts(x.as_ptr().cast(), size) },
                rows,
                is_constant: false,
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt32, [4]),
                data: BufferView::from_slice(&indices),
                rows,
                is_constant: false,
            },
        ];
        let (expected, _, _) = run(None, &graph, &inputs, rows);
        let (actual, on_device, steps) = run(Some(device), &graph, &inputs, rows);
        assert!(
            on_device.iter().all(|&on_device| on_device),
            "a step ran on the CPU: {body} of {dtype:?}"
        );
        let is_nan = |x: u32| f32::from_bits(x).is_nan();
        for (expected, actual) in expected.iter().zip(&actual) {
            for (position, (&x, &y)) in expected.iter().zip(actual).enumerate() {
                assert!(
                    x == y || is_nan(x) && is_nan(y),
                    "{body} of {dtype:?}, {rows} rows, word {position}: {x:#x} {y:#x}"
                );
            }
        }
        fused = steps;
    }
    fused
}

#[test]
fn every_type_moves_and_converts_like_on_the_cpu() {
    let mut device = Device::new().unwrap();
    let device = &mut device;
    for dtype in TYPES {
        for body in [
            "(transpose x 2 0 1)",
            "(slice x 1 1 3)",
            "(slice x 2 1 1)",
            "(concat x x 0)",
            "(concat (slice x 2 0 1) x 2)",
            "(transpose (concat x x 2) 1 0 2)",
            "(slice (transpose (concat x x 1) 2 1 0) 1 2 7)",
            "(gather x i 1)",
            "(transpose (gather x i 1) 1 0 2)",
        ] {
            check(device, dtype, body);
        }
        for to in TYPES {
            check(device, dtype, &format!("(convert x {to:?})"));
            check(
                device,
                dtype,
                &format!("(transpose (convert (slice x 2 1 2) {to:?}) 1 2 0)"),
            );
            check(
                device,
                dtype,
                &format!("(convert (mul (convert x Float32) 0.75) {to:?})"),
            );
        }
        let steps = check(
            device,
            dtype,
            "(keep (max (mul (convert (slice x 2 1 2) Float32) 0.5) 3.0) (less (convert (slice x 2 0 2) Float32) 90.0))",
        );
        assert!(steps > 1);
    }
}

#[path = "../../tensor-engine-runtime/tests/common/wide.rs"]
mod wide;
#[test]

fn widened_arithmetic() {
    wide::check(&mut Device::new().unwrap(), true);
}

#[path = "../../tensor-engine-runtime/tests/common/tile_sum.rs"]
mod tile_sum;
#[test]
fn tiled_sum_precision() {
    tile_sum::check(&mut Device::new().unwrap(), true, true);
}

#[path = "../../tensor-engine-runtime/tests/common/integer_panels.rs"]
mod integer_panels;
#[test]
fn integer_k_panels() {
    integer_panels::all(&mut Device::new().unwrap(), true);
}

#[path = "../../tensor-engine-runtime/tests/common/axis_tiles.rs"]
mod axis_tiles;
#[test]
fn axis_tiles() {
    axis_tiles::check(&mut Device::new().unwrap(), true);
}

#[path = "../../tensor-engine-runtime/tests/common/storage.rs"]
mod storage;
#[test]
fn storage_panels() {
    storage::check(&mut Device::new().unwrap());
}

#[path = "../../tensor-engine-runtime/tests/common/coverage.rs"]
mod coverage;
#[test]
fn operator_coverage() {
    let mut device = Device::new().unwrap();
    coverage::direct(&device);
    coverage::matrix(&mut device, false);
}

#[test]
fn large_top_k() {
    let mut device = Device::new().unwrap();
    coverage::top_k(&mut device, false);
}

/// Time nine alternating permutations in one strict device graph. Only
/// the initial upload and final correctness readback are outside the timer.
#[test]
#[ignore = "M4 Pro resident transpose benchmark"]
fn transpose_benchmark() {
    use std::{sync::Arc, time::Instant};
    use tensor_engine_runtime::Device as _;
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    for (rows, m, n) in [
        (1, 512, 512),
        (1, 2048, 2048),
        (1, 1023, 2049),
        (16, 128, 512),
        (1, 4096, 256),
        (1, 256, 4096),
    ] {
        let mut expr = String::from("x");
        for _ in 0..9 {
            expr = format!("(transpose {expr} 1 0)");
        }
        let graph: Graph = format!("(graph (per_row x Float32) (output {expr}))")
            .parse()
            .unwrap();
        let shape = TensorDescriptor::new(DType::Float32, [m, n]);
        let g = graph.resolve(std::slice::from_ref(&shape)).unwrap();
        let data: Vec<_> = (0..(rows * m * n) as u32).collect();
        // execute_batch_resident uses Arc for every backend. This test
        // keeps the Metal device and all its allocations on this thread.
        #[allow(clippy::arc_with_non_send_sync)]
        let input = [Some(Arc::new(
            tensor_engine_runtime::Device::upload(&mut gpu, BufferView::from_slice(&data)).unwrap(),
        ))];
        let args = [TensorBatch {
            descriptor: shape,
            rows,
            is_constant: false,
            data: BufferView::from_bytes(&[]),
        }];
        let mut session = DeviceSession::new(&mut gpu);
        let mut elapsed = Vec::new();
        let mut last = None;
        for run in 0..13 {
            let start = Instant::now();
            let mut out = session
                .execute_batch_resident(&g, &args, &input, &[], rows, BUDGET)
                .unwrap();
            let ns = start.elapsed().as_nanos();
            if run > 1 {
                elapsed.push(ns);
            }
            assert_eq!(session.resources().uploaded_bytes, 0);
            assert_eq!(session.resources().downloaded_bytes, 0);
            last = out.pop();
        }
        elapsed.sort_unstable();
        let peak = session.resources().peak_bytes;
        drop(session);
        let mut result = vec![0u32; data.len()];
        gpu.download_output(
            &last.unwrap(),
            &mut MutableBufferView::from_slice(&mut result),
        )
        .unwrap();
        for (i, &v) in result.iter().enumerate() {
            let plane = i / (m * n);
            assert_eq!(v as usize, plane * m * n + (i % m) * n + i / m % n);
        }
        println!(
            "transpose,{rows},{m},{n},{peak},{}",
            elapsed
                .iter()
                .map(u128::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }
}

#[test]
fn tiled_permutations_preserve_every_bit() {
    let mut device = Device::new().unwrap();
    for dtype in TYPES.into_iter().chain([DType::Float64]) {
        for (shape, permutation) in [
            (vec![32, 32], "1 0"),
            (vec![31, 67], "1 0"),
            (vec![3, 35, 2, 65], "3 2 0 1"),
            (vec![2, 33, 63], "0 2 1"),
        ] {
            let rows = 3;
            let descriptor = TensorDescriptor::new(dtype, shape);
            let size = descriptor.byte_size(rows).unwrap();
            let mut data = words(size / dtype.width(), dtype);
            if dtype == DType::Float64 {
                data[..4].copy_from_slice(&[0x1234, 0x7ff8_0000, 0, 0x8000_0000]);
            }
            let input = [TensorBatch {
                descriptor,
                rows,
                is_constant: false,
                // SAFETY: words covers size bytes and outlives both runs.
                data: unsafe { BufferView::from_raw_parts(data.as_ptr().cast(), size) },
            }];
            let graph: Graph =
                format!("(graph (per_row x {dtype:?}) (output (transpose x {permutation})))")
                    .parse()
                    .unwrap();
            let (expected, _, _) = run(None, &graph, &input, rows);
            let (actual, placement, _) = run(Some(&mut device), &graph, &input, rows);
            assert_eq!(placement, [true]);
            assert_eq!(expected, actual, "{dtype:?} {permutation}");
        }
    }
}
