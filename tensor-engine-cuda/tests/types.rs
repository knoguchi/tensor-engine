//! Conversions and operators that move elements, for every type that the GPU
//! has, against the CPU.
#![cfg(any(target_os = "linux", te_rocm))]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{DeviceSession, execute};

const BUDGET: usize = 1 << 28;
const TYPES: [DType; 10] = DType::ALL;

/// Pack into 64-bit words so even Float64 buffers have natural alignment.
fn words(count: usize, dtype: DType) -> Vec<u64> {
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
    if dtype == DType::Float64 {
        let values = [
            0.,
            -0.,
            0.99,
            -1.5,
            127.,
            128.,
            -129.,
            255.9,
            256.,
            16_777_217.,
            4_294_967_295.,
            4_294_967_296.,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        return (0..count)
            .map(|i| values[i % values.len()].to_bits())
            .collect();
    }
    let words: Vec<u32> = match dtype {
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
    };
    words
        .chunks(2)
        .map(|pair| u64::from(pair[0]) | (u64::from(*pair.get(1).unwrap_or(&0)) << 32))
        .collect()
}

/// Returns the outputs, where each step ran, and the number of steps with
/// fusion.
fn run(
    device: Option<&mut Device>,
    graph: &Graph,
    inputs: &[TensorBatch<'_>],
    rows: usize,
) -> (Vec<Vec<u64>>, Vec<bool>, usize) {
    let types: Vec<_> = inputs.iter().map(|i| i.descriptor.clone()).collect();
    let resolved = graph.resolve(&types).unwrap();
    let descriptors = resolved.output_descriptors();
    // Bytes after the end must stay as they are.
    let mut data: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![0x5a5a_5a5a_5a5a_5a5au64; ty.byte_size(rows).unwrap().div_ceil(8) + 1])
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
            let cones = Cones::new(graph);
            DeviceSession::new(device)
                .execute(&resolved, inputs, &[], &mut outputs, BUDGET)
                .unwrap();
            let mut session = DeviceSession::new(device);
            session.set_profiling(true);
            session
                .execute(&resolved, inputs, &[], &mut outputs, BUDGET)
                .unwrap();
            on_device = session.profile().iter().map(|op| op.on_device).collect();
            session.set_fusion(Expressions::new(&cones));
            session
                .execute(&resolved, inputs, &[], &mut outputs, BUDGET)
                .unwrap();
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

        let resolved = graph
            .resolve(&inputs.each_ref().map(|i| i.descriptor.clone()))
            .unwrap();
        for ((expected, actual), desc) in expected
            .iter()
            .zip(&actual)
            .zip(resolved.output_descriptors())
        {
            for (position, (&x, &y)) in expected.iter().zip(actual).enumerate() {
                assert!(
                    x == y
                        || match desc.dtype {
                            DType::Float64 =>
                                f64::from_bits(x).is_nan() && f64::from_bits(y).is_nan(),
                            DType::Float32 => [0, 32].into_iter().all(|shift| {
                                let (a, b) = ((x >> shift) as u32, (y >> shift) as u32);
                                a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
                            }),
                            _ => false,
                        },
                    "{body} of {dtype:?}, {rows} rows, word {position}: {x:#x} {y:#x}"
                );
            }
        }
        fused = steps;
    }
    fused
}

#[test]
#[ignore = "needs a CUDA GPU"]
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
        // Of the types, one kernel reads these.
        if let DType::Float32 | DType::UInt32 | DType::Int8 | DType::UInt8 = dtype {
            assert_eq!(steps, 1, "one kernel for {dtype:?}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn double_computation_and_stable_topk_stay_on_device() {
    let mut device = Device::new().unwrap();
    let rows = 3;
    // Distinct doubles collapse to one Float32. Include ties across a warp.
    let mut values: Vec<_> = (0..rows * 4 * 129)
        .map(|i| 1. + ((i * 13) % 131) as f64 * 1e-10)
        .collect();
    values[0] = 1.0001;
    values[40] = values[0];
    let input = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [4, 129]),
        rows,
        is_constant: false,
        data: BufferView::from_slice(&values),
    };
    let weights: Vec<_> = (0..rows * 129 * 3).map(|i| (i % 17) as f64 / 17.).collect();
    let matrix = TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, [129, 3]),
        rows,
        is_constant: false,
        data: BufferView::from_slice(&weights),
    };
    let inputs = [input, matrix];
    let graph: Graph = "(graph (per_row x Float64) (per_row w Float64)
        (output (add x 1.00000000001) (mul x x) (min x 1.0) (max x 1.0)
        (less x 1.0000000001) (equal x 1.0) (keep x (less x 1.0000000002))
        (abs (mul x -1.0)) (exp x) (sqrt x) (reciprocal x)
        (reduce_prod x 0) (reduce_sum x 1) (reduce_min x 0) (reduce_max x 1)
        (cumulative_sum x) (cumulative_min x) (cumulative_max x) (softmax x)
        (top_k_indices x 3) (top_k_values x 3) (top_k_values x 65) (top_k_indices x 65)
        (matmul x w)))"
        .parse()
        .unwrap();
    let resolved = graph
        .resolve(&inputs.each_ref().map(|v| v.descriptor.clone()))
        .unwrap();
    let (cpu, _, _) = run(None, &graph, &inputs, rows);
    let (cuda, steps, _) = run(Some(&mut device), &graph, &inputs, rows);
    assert!(
        !steps.is_empty() && steps.iter().all(|&gpu| gpu),
        "{steps:?}"
    );
    for (index, ((a, b), ty)) in cpu
        .iter()
        .zip(&cuda)
        .zip(resolved.output_descriptors())
        .enumerate()
    {
        if ty.dtype == DType::UInt32 {
            assert_eq!(a, b);
            continue;
        }
        for (&x, &y) in a.iter().zip(b).take(ty.byte_size(rows).unwrap() / 8) {
            let (x, y) = (f64::from_bits(x), f64::from_bits(y));
            assert!(
                (x - y).abs() <= 1e-12 * (1. + x.abs()),
                "output {index}: {x} vs {y}"
            );
        }
    }
}

#[path = "../../tensor-engine-runtime/tests/common/wide.rs"]
mod wide;
#[test]
#[ignore = "needs a CUDA GPU"]
fn widened_arithmetic() {
    wide::check(&mut Device::new().unwrap(), true);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn u8_product() {
    use tensor_engine_cuda::EpilogueMode::{Auto, Fused, Separate};
    let mut device = Device::new().unwrap();
    for (rows, height, constant, extra, policy, fused) in [
        (1, 1, false, "", Auto, true),
        (8, 1, false, "", Auto, true),
        (9, 1, false, "", Auto, false),
        (8, 1, false, "", Separate, false),
        (5, 13, false, "", Fused, true),
        (5, 13, true, "", Fused, true),
        (3, 1, false, "a", Fused, false),
        (3, 1, false, "(add a a)", Fused, false),
    ] {
        let ir: Graph = format!(
            "(graph (per_row x UInt8) (shared w Float32)
          (let* ((a (convert x Float32))) (output (matmul a w) {extra})))"
        )
        .parse()
        .unwrap();
        let (k, n) = (35, 67);
        let x: Vec<_> = (0..k * height * if constant { 1 } else { rows })
            .map(|i| (i * 71 + 255) as u8)
            .collect();
        let w: Vec<_> = (0..k * n).map(|i| (i % 17) as f32 - 8.).collect();
        let inputs = [
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::UInt8, [height, k]),
                is_constant: constant,
                rows,
                data: BufferView::from_slice(&x),
            },
            TensorBatch {
                descriptor: TensorDescriptor::new(DType::Float32, [k, n]),
                is_constant: true,
                rows,
                data: BufferView::from_slice(&w),
            },
        ];
        let g = ir
            .resolve(&inputs.each_ref().map(|v| v.descriptor.clone()))
            .unwrap();
        let cones = Cones::new(&ir);
        let mut session = DeviceSession::new(&mut device);
        session.set_fusion(Expressions::new(&cones).with_epilogues(policy));
        session.set_profiling(true);
        let run = |gpu: Option<&mut DeviceSession<'_, Device>>| {
            let desc = g.output_descriptors();
            let mut data: Vec<_> = desc
                .iter()
                .map(|d| vec![f32::NAN; d.byte_size(rows).unwrap() / 4])
                .collect();
            let mut out: Vec<_> = desc
                .iter()
                .zip(&mut data)
                .map(|(d, v)| TensorBatchOutput {
                    descriptor: d.clone(),
                    rows,
                    data: MutableBufferView::from_slice(v),
                })
                .collect();
            if let Some(s) = gpu {
                s.execute(&g, &inputs, &[], &mut out, BUDGET).unwrap();
            } else {
                execute(&g, &inputs, &mut out).unwrap();
            }
            data
        };
        assert_eq!(run(Some(&mut session)), run(None));
        assert_eq!(
            session
                .profile()
                .iter()
                .any(|p| p.fused == Some("UInt8MatMul")),
            fused
        );
    }
}

#[path = "../../tensor-engine-runtime/tests/common/tile_sum.rs"]
mod tile_sum;
#[test]
#[ignore = "needs a CUDA GPU"]
fn tiled_sum_precision() {
    tile_sum::check(&mut Device::new().unwrap(), true, true);
}

#[path = "../../tensor-engine-runtime/tests/common/integer_panels.rs"]
mod integer_panels;
#[test]
#[ignore = "requires CUDA"]
fn integer_k_panels() {
    integer_panels::all(&mut Device::new().unwrap(), true);
}

#[path = "../../tensor-engine-runtime/tests/common/axis_tiles.rs"]
mod axis_tiles;
#[test]
#[ignore = "needs a CUDA GPU"]
fn axis_tiles() {
    axis_tiles::check(&mut Device::new().unwrap(), true);
}

#[path = "../../tensor-engine-runtime/tests/common/storage.rs"]
mod storage;
#[test]
#[ignore = "requires CUDA"]
fn storage_panels() {
    storage::check(&mut Device::new().unwrap());
}

#[path = "../../tensor-engine-runtime/tests/common/coverage.rs"]
mod coverage;
#[test]
#[ignore = "requires CUDA"]
fn operator_coverage() {
    let mut device = Device::new().unwrap();
    coverage::direct(&device);
    coverage::matrix(&mut device, true);
}

#[test]
#[ignore = "requires CUDA"]
fn large_top_k() {
    let mut device = Device::new().unwrap();
    coverage::top_k(&mut device, true);
}
