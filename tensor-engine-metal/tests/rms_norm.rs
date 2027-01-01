//! Last-axis RMS normalization on resident buffers.
#![cfg(target_os = "macos")]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
use tensor_engine_ir::Graph;
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{Device as Backend, DeviceSession};

fn run(lines: usize, width: usize, rows: usize, shared: bool, bench: bool) {
    let kind = if shared { "shared" } else { "per_row" };
    let graph: Graph = format!(
        "(graph (per_row x Float32) ({kind} w Float32)
        (let* ((sum (reduce_sum (mul x x) 1))
               (inv (reciprocal (sqrt (add (mul sum {:?}) 0.000001)))))
          (output (mul (mul x inv) w))))",
        1.0 / width as f64
    )
    .parse()
    .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [lines, width]),
        TensorDescriptor::new(DType::Float32, [1, width]),
    ];
    let g = graph.resolve(&types).unwrap();
    let data: [Vec<f32>; 2] = std::array::from_fn(|i| {
        let n = types[i]
            .byte_size(if i == 1 && shared { 1 } else { rows })
            .unwrap()
            / 4;
        (0..n)
            .map(|j| (j * 53 + i) % 409)
            .map(|v| v as f32 / 115. - 1.5)
            .collect()
    });
    let args: [_; 2] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1 && shared,
        data: BufferView::from_slice(&data[i]),
    });
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    #[allow(clippy::arc_with_non_send_sync)]
    let buffers = data.each_ref().map(|d| {
        Some(Arc::new(
            Backend::upload(&mut gpu, BufferView::from_slice(d)).unwrap(),
        ))
    });
    let cache = Expressions::new(&g, rows);
    let mut session = DeviceSession::new(&mut gpu);
    session.set_fusion(&cache);
    let mut times = Vec::new();
    let mut out = vec![0f32; data[0].len()];
    let trials = if bench { 36 } else { 1 };
    let mut last = None;
    for t in 0..trials {
        let start = Instant::now();
        let y = session
            .execute_batch_resident(&g, &args, &buffers, &[], rows, 1 << 29)
            .unwrap();
        if t >= 5 {
            times.push(start.elapsed().as_nanos());
        }
        assert_eq!(session.resources().uploaded_bytes, 0);
        assert_eq!(session.resources().downloaded_bytes, 0);
        if t + 1 == trials {
            last = Some(y);
        }
    }
    drop(session);
    gpu.download_output(
        &last.unwrap()[0],
        &mut MutableBufferView::from_slice(&mut out),
    )
    .unwrap();
    let count = gpu.dispatch_count() / trials;
    let mut error = 0f32;
    for (i, line) in data[0].chunks_exact(width).enumerate() {
        let inv = (line.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64 + 1e-6)
            .sqrt()
            .recip();
        for (j, x) in line.iter().enumerate() {
            let w = data[1][if shared { j } else { (i / lines) * width + j }];
            let expected = (f64::from(*x) * inv * f64::from(w)) as f32;
            let delta = (out[i * width + j] - expected).abs();
            assert!(delta < 2e-6, "delta={delta} line {i} col {j}");
            error = error.max(delta);
        }
    }
    if bench {
        times.sort_unstable();
        eprintln!("case,{lines},{width},{rows}");
        tensor_engine_metal::flush_timeline();
        println!(
            "rms,{lines},{width},{rows},{count},{},{error},{}",
            gpu.graph_memory().2,
            times[times.len() / 2]
        );
    } else {
        assert_eq!(count, if width <= 256 { 2 } else { 1 });
    }
}

#[test]
fn multi_row_rms() {
    for shared in [true, false] {
        for width in [17, 128, 257, 1024, 4097] {
            run(3, width, 4, shared, false);
        }
    }
}

#[test]
#[ignore = "M4 Pro projection normalization benchmark"]
fn resident_rms() {
    for (lines, width, rows) in [
        (1, 1024, 1),
        (8, 128, 1),
        (32, 1024, 1),
        (128, 1024, 1),
        (8, 1025, 4),
        (1024, 128, 1),
    ] {
        run(lines, width, rows, true, true);
    }
}

#[test]
fn shared_rms_input_keeps_exposed_sum_and_exceptions() {
    use tensor_engine_core::TensorBatchOutput;
    let graph: Graph = "(graph (shared x Float32) (per_row w Float32)
        (let* ((sum (reduce_sum (mul x x) 1))
               (inv (reciprocal (sqrt (add (mul sum 0.001953125) 0.000001)))))
          (output (mul (mul x inv) w) sum)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [4, 512]);
    let g = graph.resolve(&[ty.clone(), ty.clone()]).unwrap();
    let mut x = vec![1f32; 4 * 512];
    x[0] = f32::INFINITY;
    x[512] = f32::NAN;
    x[1024..1536].fill(0.);
    let mut w = vec![1f32; 2 * 4 * 512];
    w[4 * 512..].fill(2.);
    let args: [_; 2] = std::array::from_fn(|i| TensorBatch {
        descriptor: ty.clone(),
        rows: 2,
        is_constant: i == 0,
        data: BufferView::from_slice(if i == 0 { &x } else { &w }),
    });
    let mut device = Device::new().unwrap();
    let cache = Expressions::new(&g, 2);
    let mut session = DeviceSession::new(&mut device);
    session.set_fusion(&cache);
    session.set_profiling(true);
    let mut y = vec![0f32; w.len()];
    let mut sums = [0f32; 8];
    let mut outputs = [&mut y[..], &mut sums[..]]
        .into_iter()
        .enumerate()
        .map(|(i, data)| TensorBatchOutput {
            descriptor: g.output_descriptors()[i].clone(),
            rows: 2,
            data: MutableBufferView::from_slice(data),
        })
        .collect::<Vec<_>>();
    session
        .execute(&g, &args, &[], &mut outputs, 1 << 24)
        .unwrap();
    assert!(
        session
            .profile()
            .iter()
            .any(|v| v.fused == Some("RmsNorm") && v.on_device)
    );
    for (i, row) in y.as_chunks::<2048>().0.iter().enumerate() {
        assert!(row[0].is_nan() && row[512..1024].iter().all(|v| v.is_nan()));
        assert_eq!(row[1], 0.);
        assert_eq!(row[1024], 0.);
        assert!((row[1536] - (i + 1) as f32).abs() < 2e-6);
        assert!(sums[i * 4].is_infinite() && sums[i * 4 + 1].is_nan());
        assert_eq!(&sums[i * 4 + 2..i * 4 + 4], &[0., 512.]);
    }
}
