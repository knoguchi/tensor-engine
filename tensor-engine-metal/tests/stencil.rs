//! Compare a resident neighbor stencil against scalar CPU math.
#![cfg(target_os = "macos")]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, ErrorCode, MutableBufferView, TensorBatch, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{Device as Backend, DeviceSession};

#[allow(
    clippy::arc_with_non_send_sync,
    reason = "Resident input API uses Arc within one Metal session"
)]
fn run(n: usize, trials: usize, expected: u64) {
    let graph: Graph = "(graph (per_row x Float32) (shared west UInt32) (per_row east UInt32)
    (output (add (mul x -2.0) (add (gather x west 0) (gather x east 0)))))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
    ];
    let g = graph.resolve(&types).unwrap();
    let x: Vec<f32> = (0..n).map(|i| ((i * 713) % 1009) as f32 / 997.).collect();
    let west: Vec<u32> = (0..n).map(|i| i.saturating_sub(1) as u32).collect();
    let mut east: Vec<u32> = (0..n).map(|i| ((i + 1) % n) as u32).collect();
    let mut device = Device::new().unwrap();
    let cache = Expressions::new(&g, 1);
    for invalid in [true, false] {
        if invalid {
            east[n - 1] = n as u32;
        } else {
            east[n - 1] = 0;
        }
        let args = [
            BufferView::from_slice(&x),
            BufferView::from_slice(&west),
            BufferView::from_slice(&east),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, data)| TensorBatch {
            descriptor: types[i].clone(),
            rows: 1,
            is_constant: i == 1,
            data,
        })
        .collect::<Vec<_>>();
        let inputs = args
            .iter()
            .map(|arg| Some(Arc::new(Backend::upload(&mut device, arg.data).unwrap())))
            .collect::<Vec<_>>();
        let before = device.dispatch_count();
        let mut session = DeviceSession::new(&mut device);
        session.set_fusion(&cache);
        let mut times = vec![];
        for trial in 0..trials + 3 {
            let start = Instant::now();
            let result = session.execute_batch_resident(&g, &args, &inputs, &[], 1, 1 << 28);
            if invalid {
                assert_eq!(result.err().unwrap().code(), ErrorCode::IndexOutOfRange);
                break;
            }
            let result = result.unwrap();
            let elapsed = start.elapsed().as_nanos();
            if trial >= 3 {
                times.push(elapsed);
            }
            assert_eq!(
                session.resources().uploaded_bytes + session.resources().downloaded_bytes,
                0
            );
            if trial == trials + 2 {
                let dispatches = (session.device().dispatch_count() - before) / (trials + 3) as u64;
                times.sort_unstable();
                eprintln!(
                    "stencil,{n},{trials},{dispatches},{},{}",
                    times[trials / 2],
                    session.resources().peak_bytes
                );
                if expected > 0 {
                    assert_eq!(dispatches, expected);
                }
                drop(session);
                let mut out = vec![0f32; n];
                device
                    .download_output(&result[0], &mut MutableBufferView::from_slice(&mut out))
                    .unwrap();
                for i in 0..n {
                    let scalar = x[i] * -2. + (x[west[i] as usize] + x[east[i] as usize]);
                    assert_eq!(out[i].to_bits(), scalar.to_bits());
                }
                break;
            }
        }
        tensor_engine_metal::flush_timeline();
    }
}
#[test]
fn checked_stencil() {
    run(257, 1, 1);
}
#[test]
#[ignore = "resident Metal stencil microbenchmark"]
fn stencil_benchmark() {
    for n in [4096, 221184, 1048576] {
        run(n, 101, 0);
    }
}

#[test]
fn preserve_observable_gathers() {
    use tensor_engine_runtime::Fusion;
    let selected = |outputs: &str, rows: usize| {
        let graph: Graph = format!(
            "(graph (per_row x Float32) (shared i UInt32)
             (let* ((g (gather x i 0))) (output {outputs})))"
        )
        .parse()
        .unwrap();
        let g = graph
            .resolve(&[
                TensorDescriptor::new(DType::Float32, [17]),
                TensorDescriptor::new(DType::UInt32, [17]),
            ])
            .unwrap();
        let cache = Expressions::new(&g, rows);
        cache
            .select_batch(&g, graph.outputs()[0], rows)
            .is_some_and(|s| s.name == "GatherExpression")
    };
    assert!(selected("(add x (mul g 0.5))", 1));
    assert!(selected("(add x (mul g 0.5))", 2));
    assert!(!selected("(add x (mul g 0.5)) g", 1));
    assert!(!selected("(add x (mul g 0.5)) (sqrt g)", 1));
    // A bad index at element 16 must still be reported by the original gather.
    assert!(!selected("(mul (slice g 0 0 16) 0.5)", 1));
}

#[test]
#[allow(
    clippy::arc_with_non_send_sync,
    reason = "Resident device API uses Arc"
)]
fn independent_grids_and_neighbor_maps() {
    let graph: Graph = "(graph (per_row x Float32) (shared y Float32)
        (shared west UInt32) (per_row east UInt32)
        (output (add (gather x west 0) (add (gather y east 0) (gather x east 0)))))"
        .parse()
        .unwrap();
    let (rows, n) = (4, 257);
    let types = [
        TensorDescriptor::new(DType::Float32, [n]),
        TensorDescriptor::new(DType::Float32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
        TensorDescriptor::new(DType::UInt32, [n]),
    ];
    let g = graph.resolve(&types).unwrap();
    let x: Vec<f32> = (0..rows * n).map(|i| i as f32).collect();
    let y: Vec<f32> = (0..n).map(|i| i as f32 * 2.).collect();
    let west: Vec<u32> = (0..n).map(|i| ((i + n - 1) % n) as u32).collect();
    for persistent in [false, true] {
        let mut device = Device::new().unwrap();
        if persistent {
            device = device.with_persistent_bindings();
        }
        let cache = Expressions::new(&g, rows);
        for invalid in [false, true, false] {
            let mut east: Vec<u32> = (0..rows * n)
                .map(|i| ((i + 1 + i / n) % n) as u32)
                .collect();
            if invalid {
                // This neighbor fits the allocation, but escapes the third grid.
                east[3 * n - 1] = n as u32;
            }
            let args = [
                BufferView::from_slice(&x),
                BufferView::from_slice(&y),
                BufferView::from_slice(&west),
                BufferView::from_slice(&east),
            ]
            .into_iter()
            .enumerate()
            .map(|(i, data)| TensorBatch {
                descriptor: types[i].clone(),
                rows,
                is_constant: i == 1 || i == 2,
                data,
            })
            .collect::<Vec<_>>();
            let inputs = args
                .iter()
                .map(|arg| Some(Arc::new(Backend::upload(&mut device, arg.data).unwrap())))
                .collect::<Vec<_>>();
            let mut session = DeviceSession::new(&mut device);
            session.set_fusion(&cache);
            session.set_profiling(true);
            let result = session.execute_batch_resident(&g, &args, &inputs, &[], rows, 1 << 26);
            if invalid {
                assert_eq!(result.err().unwrap().code(), ErrorCode::IndexOutOfRange);
                continue;
            }
            let output = result.unwrap();
            assert_eq!(session.profile().len(), 1, "{:?}", session.profile());
            assert_eq!(session.profile()[0].fused, Some("GatherExpression"));
            drop(session);
            let mut values = vec![0f32; rows * n];
            device
                .download_output(&output[0], &mut MutableBufferView::from_slice(&mut values))
                .unwrap();
            for (i, &v) in values.iter().enumerate() {
                let base = i / n * n;
                let j = east[i] as usize;
                assert_eq!(v, x[base + west[i % n] as usize] + (y[j] + x[base + j]));
            }
            device
                .download_output(
                    inputs[0].as_ref().unwrap(),
                    &mut MutableBufferView::from_slice(&mut values),
                )
                .unwrap();
            assert_eq!(values, x);
        }
    }
}
