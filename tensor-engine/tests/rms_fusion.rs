//! Check resident last-axis Float32 RMS normalization on the shared CUDA and ROCm backend.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "rocm")))]

use backend::{Cones, Device, Expressions};
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(feature = "cuda")]
use tensor_engine_cuda as backend;
use tensor_engine_ir::Graph;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use tensor_engine_rocm as backend;
use tensor_engine_runtime::{Device as Backend, DeviceSession};

const WARM: usize = 3;
const TRIALS: usize = 11;
const BUDGET: usize = 1 << 28;

fn run(gpu: &mut Device, [lines, width, rows]: [usize; 3], shared: bool, full: bool, bench: bool) {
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
        TensorDescriptor::new(DType::Float32, [if full { lines } else { 1 }, width]),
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

    let cones = Cones::new(&graph);
    #[allow(clippy::arc_with_non_send_sync)]
    let inputs = args
        .each_ref()
        .map(|a| Some(Arc::new(Backend::upload(gpu, a.data).unwrap())));
    let mut reference = Vec::with_capacity(data[0].len());
    for (i, line) in data[0].chunks_exact(width).enumerate() {
        let inv = (line.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64 + 1e-6)
            .sqrt()
            .recip();
        let weight_row = if shared { 0 } else { i / lines };
        let weight_line = if full {
            weight_row * lines + i % lines
        } else {
            weight_row
        };
        for (j, x) in line.iter().enumerate() {
            let w = data[1][weight_line * width + j];
            reference.push((f64::from(*x) * inv * f64::from(w)) as f32);
        }
    }
    let mut control = None;
    for enabled in [false, true] {
        let mut session = DeviceSession::new(gpu);
        session.set_fusion(Expressions::new(&cones).with_rms_norm(enabled));
        let fused = enabled && width > 256;
        let name = if fused { "RmsNorm" } else { "Expression" };
        let steps = if fused { 1 } else { 2 };
        let runs = if bench { 1 + WARM + TRIALS } else { 2 };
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

        let mut values = vec![f32::NAN; reference.len()];
        gpu.download_output(
            &result.unwrap()[0],
            &mut MutableBufferView::from_slice(&mut values),
        )
        .unwrap();
        let max_error = |expected: &[f32]| {
            let mut error = 0f32;
            for (i, (&value, &x)) in values.iter().zip(expected).enumerate() {
                let delta = (value - x).abs();
                assert!(
                    delta < 4e-6,
                    "{name} width={width} at {i} got {value} expected {x}"
                );
                error = error.max(delta);
            }
            error
        };
        let error = max_error(&reference);
        let delta = max_error(control.get_or_insert_with(|| values.clone()));
        if bench {
            times.sort_unstable();
            let variant = if enabled { "fused" } else { "separate" };
            println!(
                "rms,{lines},{width},{rows},{variant},{name},{steps},{peak},{error},{delta},{}",
                times[TRIALS / 2]
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
fn multi_row_rms() {
    let gpu = &mut Device::new().unwrap();
    for shared in [true, false] {
        for full in [true, false] {
            for width in [17, 128, 255, 256, 257, 1024, 4097] {
                run(gpu, [3, width, 4], shared, full, false);
            }
        }
    }
}

/// For each shape run separate first, then enable RMS fusion. The fusion
/// column identifies actual execution, including short-line fallback.
/// Each variant uses one placement probe, three warmups and eleven timed
/// forwards. Upload once per shape and read only the last output per variant.
#[test]
#[ignore = "resident CUDA or HIP RMS normalization microbenchmark"]
fn measure() {
    let gpu = &mut Device::new().unwrap();
    println!(
        "case,lines,width,rows,variant,fusion,graph_ops,peak_device_bytes,max_cpu_error,max_separate_error,median_ns"
    );
    for shape in [
        [1, 1024, 1],
        [8, 128, 1],
        [32, 1024, 1],
        [128, 1024, 1],
        [8, 1025, 4],
        [1024, 128, 1],
        [8, 4097, 1],
    ] {
        run(gpu, shape, true, false, true);
    }
}

#[test]
#[ignore = "requires CUDA or HIP"]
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
    let cones = Cones::new(&graph);
    let mut session = DeviceSession::new(&mut device);
    session.set_fusion(Expressions::new(&cones));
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
