#![cfg(target_os = "macos")]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{Device as Backend, DeviceSession, execute};

const BUDGET: usize = 1 << 29;

struct Run {
    result: Vec<f32>,
    times: Vec<u128>,
    dispatches: u64,
    mps: u64,
    peak: usize,
}

fn compare(rows: usize, dims: [usize; 3], layout: &str, shared: bool, trials: usize, pair: usize) {
    let [m, k, n] = dims;
    let left = layout.contains('L');
    let right = layout.contains('R');
    let x = if left { "(transpose x 1 0)" } else { "x" };
    let y = if right { "(transpose y 1 0)" } else { "y" };
    let kind = if shared { "shared" } else { "per_row" };
    let graph: Graph =
        format!("(graph (per_row x Float32) ({kind} y Float32) (output (matmul {x} {y})))")
            .parse()
            .unwrap();
    let types = [
        if left { [k, m] } else { [m, k] },
        if right { [n, k] } else { [k, n] },
    ]
    .map(|shape| TensorDescriptor::new(DType::Float32, shape));
    let g = graph.resolve(&types).unwrap();
    let inputs: [Vec<f32>; 2] = std::array::from_fn(|i| {
        let len = types[i]
            .byte_size(if shared && i == 1 { 1 } else { rows })
            .unwrap()
            / 4;
        (0..len)
            .map(|j| ((j * 7919 + 37 * i) % 1009) as f32 / 1009. - 0.5)
            .collect()
    });
    let args: [_; 2] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1 && shared,
        data: BufferView::from_slice(&inputs[i]),
    });
    let mut cpu = vec![0f32; rows * m * n];
    execute(
        &g,
        &args,
        &mut [TensorBatchOutput {
            descriptor: g.output_descriptors()[0].clone(),
            rows,
            data: MutableBufferView::from_slice(&mut cpu),
        }],
    )
    .unwrap();

    let run = |fused| {
        let mut device = Device::new().unwrap();
        device.trace_graph_memory();
        // The resident API shares ownership through Arc even on a single Metal thread.
        #[allow(clippy::arc_with_non_send_sync)]
        let on_device = inputs.each_ref().map(|data| {
            Some(Arc::new(
                Backend::upload(&mut device, BufferView::from_slice(data)).unwrap(),
            ))
        });
        let cache = Expressions::new(&g, rows);
        let mut session = DeviceSession::new(&mut device);
        if fused {
            session.set_fusion(&cache);
        }
        let mut times = Vec::new();
        let mut result = vec![0f32; cpu.len()];
        let mut counts = None;
        for i in 0..trials + 3 {
            let start = Instant::now();
            let out = session
                .execute_batch_resident(&g, &args, &on_device, &[], rows, BUDGET)
                .unwrap();
            let ns = start.elapsed().as_nanos();
            if i >= 3 {
                times.push(ns);
            }
            assert_eq!(session.resources().downloaded_bytes, 0);
            assert_eq!(session.resources().uploaded_bytes, 0);
            if i == trials + 2 {
                let gpu = session.device();
                counts = Some((
                    gpu.dispatch_count(),
                    gpu.mps_product_count(),
                    gpu.graph_memory().2,
                ));
                drop(session);
                device
                    .download_output(&out[0], &mut MutableBufferView::from_slice(&mut result))
                    .unwrap();
                break;
            }
        }
        if std::env::var_os("TE_METAL_TIMELINE").is_some() {
            eprintln!("case,{pair},{layout},{rows},{m},{k},{n},{fused}");
            tensor_engine_metal::flush_timeline();
        }
        let (dispatches, mps, peak) = counts.unwrap();
        let reps = trials as u64 + 3;
        assert_eq!((dispatches % reps, mps % reps), (0, 0));
        Run {
            result,
            times,
            dispatches: dispatches / reps,
            mps: mps / reps,
            peak,
        }
    };
    let [before, after] = if pair % 2 == 1 {
        [run(false), run(true)]
    } else {
        let after = run(true);
        [run(false), after]
    };
    let err = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0f32, f32::max)
    };
    let difference = err(&before.result, &after.result);
    let tolerance = 1e-5 * cpu.iter().map(|x| x.abs()).fold(1f32, f32::max);
    assert!(difference <= tolerance);
    let transposed_bytes =
        4 * (usize::from(left) * inputs[0].len() + usize::from(right) * inputs[1].len());
    assert!(after.peak < before.peak);
    assert_eq!(before.dispatches + before.mps, 1 + layout.len() as u64);
    assert_eq!(after.dispatches + after.mps, 1);
    assert_eq!(
        after.peak,
        4 * (inputs[0].len() + inputs[1].len() + cpu.len())
    );
    assert_eq!(before.peak - after.peak, transposed_bytes);
    for (variant, r) in [("separate", before), ("fused", after)] {
        let error = err(&cpu, &r.result);
        assert!(error <= tolerance, "{layout} {dims:?} error {error}");
        if trials == 1 {
            continue;
        }
        println!(
            "product,{pair},{layout},{shared},{rows},{m},{k},{n},{variant},{},{},{},{error},{difference},{}",
            r.dispatches,
            r.mps,
            r.peak,
            r.times
                .iter()
                .map(u128::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
    }
}

#[test]
fn transpose_products() {
    for layout in ["L", "R", "LR"] {
        for shared in [true, false] {
            compare(3, [3, 5, 7], layout, shared, 1, 1);
            compare(3, [33, 65, 61], layout, shared, 1, 1);
            compare(3, [32, 64, 32], layout, shared, 1, 1);
        }
    }
}

#[test]
#[ignore = "M4 Pro resident products"]
fn measure() {
    for pair in 1..=4 {
        for layout in ["R", "L", "LR"] {
            for rows in [1, 8, 32] {
                for dims in [[8, 17, 9], [32, 128, 64], [63, 257, 129], [128, 512, 64]] {
                    compare(rows, dims, layout, true, 21, pair);
                }
            }
        }
    }
}

#[test]
fn exposed_transpose_remains_an_output() {
    let graph: Graph =
        "(graph (per_row x Float32) (let* ((y (transpose x 1 0))) (output y (matmul x y))))"
            .parse()
            .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [2, 3]);
    let g = graph.resolve(std::slice::from_ref(&ty)).unwrap();
    let mut gpu = Device::new().unwrap();
    let cache = Expressions::new(&g, 1);
    let mut session = DeviceSession::new(&mut gpu);
    session.set_fusion(&cache);
    session.set_profiling(true);
    let input = TensorBatch {
        descriptor: ty,
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&[1f32, 2., 3., 4., 5., 6.]),
    };
    let mut y = [0f32; 6];
    let mut xy = [0f32; 4];
    let mut out = [&mut y[..], &mut xy[..]]
        .into_iter()
        .zip(g.output_descriptors())
        .map(|(v, d)| TensorBatchOutput {
            descriptor: d.clone(),
            rows: 1,
            data: MutableBufferView::from_slice(v),
        })
        .collect::<Vec<_>>();
    session
        .execute(&g, &[input], &[], &mut out, BUDGET)
        .unwrap();
    assert_eq!(session.profile().len(), 2);
    assert!(
        session
            .profile()
            .iter()
            .all(|p| p.on_device && p.fused.is_none())
    );
    assert_eq!(y, [1., 4., 2., 5., 3., 6.]);
    assert_eq!(xy, [14., 32., 32., 77.]);
}

#[test]
#[ignore = "GPU timestamps for one-axis perturbations around the edge case"]
fn profile_edges() {
    for pair in 1..=4 {
        for dims in [
            [63, 257, 129],
            [63, 256, 129],
            [63, 264, 129],
            [63, 257, 128],
            [64, 257, 129],
            [64, 257, 128],
            [64, 256, 128],
            [63, 256, 128],
            [63, 257, 144],
            [63, 257, 132],
        ] {
            compare(32, dims, "LR", true, 21, pair);
        }
    }
}

#[test]
fn partial_panels() {
    for layout in ["L", "LR"] {
        for dims in [
            [16, 1, 17],
            [31, 7, 33],
            [33, 8, 33],
            [39, 9, 65],
            [40, 15, 63],
            [41, 16, 40],
            [63, 257, 129],
        ] {
            compare(3, dims, layout, true, 1, 1);
        }
    }
}

#[test]
#[ignore = "M4 Pro resident products affected by the edge kernel change"]
fn measure_edges() {
    for pair in 1..=4 {
        for layout in ["L", "LR"] {
            for rows in [8, 32] {
                compare(rows, [63, 257, 129], layout, true, 21, pair);
            }
        }
    }
}
