//! Resident Float32 products on the shared CUDA and ROCm backend.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "rocm")))]

use backend::{Cones, Device, Expressions};
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(feature = "cuda")]
use tensor_engine_cuda as backend;
use tensor_engine_ir::Graph;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm as backend;
use tensor_engine_runtime::{Device as _, DeviceSession, execute};

const BUDGET: usize = 1 << 28;
const WARM: usize = 3;
const TRIALS: usize = 11;

#[derive(Clone, Copy, Default)]
struct Case {
    // Batch axes broadcast in opposite directions, independently of logical rows.
    batched: bool,
    shared: [bool; 2],
    exposed: bool,
    measure: bool,
}

fn compare(gpu: &mut Device, rows: usize, [m, k, n]: [usize; 3], layout: &str, case: Case) {
    let axes = if case.batched { "0 1 3 2" } else { "1 0" };
    let [a, b] = case.shared.map(|s| if s { "shared" } else { "per_row" });
    let transposed = [layout.contains('L'), layout.contains('R')];
    let x = if transposed[0] {
        format!("(transpose x {axes})")
    } else {
        "x".into()
    };
    let y = if transposed[1] {
        format!("(transpose y {axes})")
    } else {
        "y".into()
    };
    let body = if case.exposed {
        // The MatMul and the second output must use the very same transpose.
        format!("(let* ((xt {x})) (output (matmul xt {y}) xt))")
    } else {
        format!("(output (matmul {x} {y}))")
    };
    let graph: Graph = format!("(graph ({a} x Float32) ({b} y Float32) {body})")
        .parse()
        .unwrap();
    let types: [_; 2] = std::array::from_fn(|i| {
        let mut shape = if case.batched {
            [vec![2, 1], vec![1, 3]][i].clone()
        } else {
            vec![]
        };
        let mut matrix = [[m, k], [k, n]][i];
        if transposed[i] {
            matrix.swap(0, 1);
        }
        shape.extend(matrix);
        TensorDescriptor::new(DType::Float32, shape)
    });
    let resolved = graph.resolve(&types).unwrap();
    let data: [Vec<f32>; 2] = std::array::from_fn(|i| {
        let len = types[i]
            .byte_size(if case.shared[i] { 1 } else { rows })
            .unwrap()
            / 4;
        (0..len)
            .map(|j| ((j * 7919 + 31 * i) % 1009) as f32 / 1009. - 0.5)
            .collect()
    });
    let inputs: [_; 2] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: case.shared[i],
        data: BufferView::from_slice(&data[i]),
    });
    let descriptors = resolved.output_descriptors();
    let mut reference: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![f32::NAN; ty.byte_size(rows).unwrap() / 4])
        .collect();
    let mut outputs: Vec<_> = descriptors
        .iter()
        .zip(&mut reference)
        .map(|(ty, v)| TensorBatchOutput {
            descriptor: ty.clone(),
            rows,
            data: MutableBufferView::from_slice(v),
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs).unwrap();
    drop(outputs);

    #[allow(clippy::arc_with_non_send_sync)]
    let resident = data.each_ref().map(|v| {
        Some(Arc::new(
            tensor_engine_runtime::Device::upload(gpu, BufferView::from_slice(v)).unwrap(),
        ))
    });
    let cones = Cones::new(&graph);
    let mut control = None;
    for fuse in [false, true] {
        let mut session = DeviceSession::new(gpu);
        if fuse {
            session.set_fusion(Expressions::new(&cones));
        }
        let mut times = Vec::with_capacity(TRIALS);
        let mut last = None;
        let mut name = None;
        let mut steps = 0;
        let count = if case.measure { 1 + WARM + TRIALS } else { 1 };
        session.set_profiling(true);
        for run in 0..count {
            let start = Instant::now();
            let result = session
                .execute_batch_resident(&resolved, &inputs, &resident, &[], rows, BUDGET)
                .unwrap();
            let elapsed = start.elapsed().as_nanos();
            if run > WARM {
                times.push(elapsed);
            }
            let resources = session.resources();
            assert_eq!(
                (resources.uploaded_bytes, resources.downloaded_bytes),
                (0, 0)
            );
            if run == 0 {
                let profile = session.profile();
                assert!(
                    !profile.is_empty()
                        && profile
                            .iter()
                            .all(|op| op.on_device && op.shared_cpu_rows == 0),
                    "{profile:?}"
                );
                name = profile
                    .iter()
                    .find(|op| op.id == graph.outputs()[0])
                    .unwrap()
                    .fused;
                assert_eq!(
                    name,
                    (fuse && !case.exposed).then_some("TransposeMatMul"),
                    "{layout}, rows={rows}, {profile:?}"
                );
                steps = profile.len();
                if name.is_some() {
                    assert_eq!(steps, 1);
                }
                session.set_profiling(false);
            }
            if run + 1 == count {
                last = Some(result);
            }
        }
        let peak = session.resources().peak_bytes;
        drop(session);
        let result = last.unwrap();
        assert_eq!(result.len(), reference.len());
        let mut error = 0f32;
        let mut actual = Vec::new();
        for (buffer, expected) in result.iter().zip(&reference) {
            let mut values = vec![f32::NAN; expected.len()];
            gpu.download_output(buffer, &mut MutableBufferView::from_slice(&mut values))
                .unwrap();
            let scale = expected.iter().map(|v| v.abs()).fold(1f32, f32::max);
            for (i, (&x, &y)) in expected.iter().zip(&values).enumerate() {
                let delta = (x - y).abs();
                assert!(
                    delta <= 1e-5 * scale,
                    "{layout}, rows={rows}, fused={fuse}, [{i}] expected {x}, got {y}"
                );
                error = error.max(delta);
            }
            actual.extend(values);
        }
        let separate = control.get_or_insert_with(|| actual.clone());
        let delta = actual
            .iter()
            .zip(separate.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = separate.iter().map(|x| x.abs()).fold(1f32, f32::max);
        assert!(delta <= 1e-5 * scale);
        if case.measure {
            times.sort_unstable();
            let variant = if fuse { "fused" } else { "separate" };
            println!(
                "product,{rows},{m},{k},{n},{layout},{variant},{},{steps},{peak},{error},{delta},{}",
                name.unwrap_or("none"),
                times[TRIALS / 2]
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn last_axes_and_broadcasts() {
    let gpu = &mut Device::new().unwrap();
    for layout in ["L", "R", "LR"] {
        compare(gpu, 1, [64, 64, 64], layout, Case::default());
        compare(gpu, 1, [67, 17, 73], layout, Case::default());
        for shared in [[false, false], [true, false], [false, true]] {
            for batched in [false, true] {
                compare(
                    gpu,
                    3,
                    [33, 65, 61],
                    layout,
                    Case {
                        batched,
                        shared,
                        ..Case::default()
                    },
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn exposed_transpose() {
    compare(
        &mut Device::new().unwrap(),
        3,
        [17, 31, 23],
        "L",
        Case {
            exposed: true,
            ..Case::default()
        },
    );
}

/// For Nsight, each CSV row always covers 15 forwards, one placement probe
/// followed by 3 warmups and 11 timed runs. Only the last output is read.
/// Row order is rows, shape, layout, then separate before fused. Inputs
/// are uploaded once per pair, with a shared right operand.
#[test]
#[ignore = "resident CUDA or HIP microbenchmark"]
fn measure() {
    let gpu = &mut Device::new().unwrap();
    println!(
        "case,rows,m,k,n,layout,variant,fusion,graph_ops,peak_device_bytes,max_cpu_error,max_separate_error,median_ns"
    );
    for rows in [1, 8, 64] {
        for dims in [[64, 64, 64], [33, 65, 61], [256, 256, 256]] {
            for layout in ["L", "R", "LR"] {
                compare(
                    gpu,
                    rows,
                    dims,
                    layout,
                    Case {
                        shared: [false, true],
                        measure: true,
                        ..Case::default()
                    },
                );
            }
        }
    }
}
