//! Verify checked neighbor reads on the shared CUDA and ROCm backend.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "rocm")))]

use backend::{Cones, Device, Expressions};
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
#[cfg(feature = "cuda")]
use tensor_engine_cuda as backend;
use tensor_engine_ir::Graph;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm as backend;
use tensor_engine_runtime::{Device as Backend, DeviceSession, Fusion};

const WARM: usize = 3;
const TRIALS: usize = 11;
const BUDGET: usize = 1 << 28;

fn run(gpu: &mut Device, n: usize, rows: usize, shared_x: bool, measure: bool) {
    let graph: Graph = "(graph (per_row x Float32) (shared west UInt32) (per_row east UInt32)
        (output (add (mul x -2.0) (add (gather x west 0) (gather x east 0)))))"
        .replace("per_row x", if shared_x { "shared x" } else { "per_row x" })
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
    ];
    let g = graph.resolve(&types).unwrap();
    let cones = Cones::new(&graph);
    let x: Vec<f32> = (0..n * if shared_x { 1 } else { rows })
        .map(|i| ((i * 713) % 1009) as f32 / 997.)
        .collect();
    let west: Vec<u32> = (0..n).map(|i| i.saturating_sub(1) as u32).collect();
    let east: Vec<u32> = (0..n * rows)
        .map(|i| ((i + 1 + i / n) % n) as u32)
        .collect();
    let args = [
        BufferView::from_slice(&x),
        BufferView::from_slice(&west),
        BufferView::from_slice(&east),
    ];
    let args: [_; 3] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1 || (i == 0 && shared_x),
        data: args[i],
    });
    #[allow(clippy::arc_with_non_send_sync)]
    let inputs = args
        .each_ref()
        .map(|a| Some(Arc::new(Backend::upload(gpu, a.data).unwrap())));
    // Only the resident buffers contain invalid indices. Testing each direction
    // independently also checks that the first failure does not poison a retry.
    let mut invalid = Vec::new();
    if !measure {
        // In a batch, n is in bounds for the flattened allocation but
        // escapes the current grid. Also check the tail and UInt32 maximum.
        for (slot, mut indices, at, bad_index) in [
            (1, west.clone(), n - 1, n as u32),
            (2, east.clone(), (rows / 2 + 1) * n - 1, n as u32),
            (2, east.clone(), rows * n - 1, u32::MAX),
        ] {
            indices[at] = bad_index;
            let mut bad = inputs.clone();
            #[allow(clippy::arc_with_non_send_sync)]
            let buf = Arc::new(Backend::upload(gpu, BufferView::from_slice(&indices)).unwrap());
            bad[slot] = Some(buf);
            invalid.push(bad);
        }
    }
    let mut control = None;
    for fused in [false, true] {
        let mut session = DeviceSession::new(gpu);
        session.set_fusion(Expressions::new(&cones).with_stencil(fused));
        for bad in &invalid {
            let error = session
                .execute_batch_resident(&g, &args, bad, &[], rows, BUDGET)
                .err()
                .unwrap();
            assert_eq!(error.code(), ErrorCode::IndexOutOfRange);
        }
        let name = if fused {
            "GatherExpression"
        } else {
            "Expression"
        };
        let steps = if fused { 1 } else { 3 };
        let runs = if measure { 1 + WARM + TRIALS } else { 2 };
        let mut times = Vec::with_capacity(TRIALS);
        let mut result = None;
        session.set_profiling(true);
        for i in 0..runs {
            let start = Instant::now();
            let out = session
                .execute_batch_resident(&g, &args, &inputs, &[], rows, BUDGET)
                .unwrap();
            if i > WARM {
                times.push(start.elapsed().as_nanos());
            }
            let stats = session.resources();
            assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (0, 0));
            if i == 0 {
                let profile = session.profile();
                assert_eq!(profile.len(), steps, "{profile:?}");
                assert!(
                    profile
                        .iter()
                        .all(|p| p.on_device && p.shared_cpu_rows == 0)
                );
                assert_eq!(profile.last().unwrap().fused, Some(name));
                session.set_profiling(false);
            }
            if i + 1 == runs {
                result = Some(out);
            }
        }
        let peak = session.resources().peak_bytes;
        drop(session);
        let mut values = vec![f32::NAN; n * rows];
        gpu.download_output(
            &result.unwrap()[0],
            &mut MutableBufferView::from_slice(&mut values),
        )
        .unwrap();
        let mut error = 0f32;
        for (i, &value) in values.iter().enumerate() {
            let offset = if shared_x { 0 } else { i / n * n };
            let cell = i % n;
            let expected = x[offset + cell] * -2.0
                + (x[offset + west[cell] as usize] + x[offset + east[i] as usize]);
            assert_eq!(value.to_bits(), expected.to_bits(), "{name} at {i}");
            error = error.max((value - expected).abs());
        }
        if let Some(previous) = &control {
            assert_eq!(&values, previous);
        } else {
            control = Some(values);
        }
        if measure {
            times.sort_unstable();
            let variant = if fused { "fused" } else { "separate" };
            println!(
                "stencil,{n},{variant},{name},{steps},{peak},{error},{}",
                times[TRIALS / 2]
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn checked_stencil() {
    let mut gpu = Device::new().unwrap();
    for n in [257, 4096] {
        run(&mut gpu, n, 1, false, false);
        run(&mut gpu, n, 3, false, false);
        run(&mut gpu, n, 3, true, false);
    }
}

#[test]
fn preserve_observable_gathers() {
    let selected = |output: &str, rows: usize| {
        let graph: Graph = format!(
            "(graph (per_row x Float32) (shared i UInt32)
             (let* ((g (gather x i 0))) (output {output})))"
        )
        .parse()
        .unwrap();
        let g = graph
            .resolve(&[
                TensorDescriptor::new(DType::Float32, [17]),
                TensorDescriptor::new(DType::UInt32, [17]),
            ])
            .unwrap();
        let cones = Cones::new(&graph);
        let expressions = Expressions::new(&cones);
        expressions
            .select_batch(&g, graph.outputs()[0], rows)
            .is_some_and(|s| s.name == "GatherExpression")
    };
    assert!(selected("(add x (mul g 0.5))", 1));
    assert!(selected("(add x (mul g 0.5))", 2));
    assert!(!selected("(add x (mul g 0.5)) g", 1));
    assert!(!selected("(add x (mul g 0.5)) (sqrt g)", 1));
    // A slice must not hide invalid indices in the discarded tail.
    assert!(!selected("(mul (slice g 0 0 16) 0.5)", 1));
}

/// Each CSV line covers 15 forwards, one placement probe followed by
/// three warmups and eleven timed runs. Each length uses the original
/// Expression path first and GatherExpression second. Inputs are uploaded
/// once per pair. Only the final output of each variant is downloaded.
#[test]
#[ignore = "resident CUDA or HIP stencil microbenchmark"]
fn measure() {
    let mut gpu = Device::new().unwrap();
    println!("case,n,variant,fusion,graph_ops,peak_device_bytes,max_cpu_error,median_ns");
    for n in [4096, 221184, 1048576] {
        run(&mut gpu, n, 1, false, true);
    }
}
