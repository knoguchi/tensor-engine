//! Synchronous CPU and GPU graph calls, including upload and readback.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
    memory::{Space, peak, reset_peaks},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

fn data(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) - 0.5
        })
        .collect()
}

fn measure(
    gpu: &mut Device,
    case: &str,
    rows: usize,
    input: &[usize],
    filter: [usize; 4],
    args: &str,
    per_row: bool,
) {
    let card = if per_row { "per_row" } else { "shared" };
    let text =
        format!("(graph (per_row x Float32) ({card} w Float32) (output (conv2d x w {args})))");
    let graph: Graph = text.parse().unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, input),
        TensorDescriptor::new(DType::Float32, filter),
    ];
    let g = graph.resolve(&types).unwrap();
    let src = data(types[0].byte_size(rows).unwrap() / 4, 123456);
    let weights = data(
        types[1].byte_size(if per_row { rows } else { 1 }).unwrap() / 4,
        76543,
    );
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1 && !per_row,
        data: BufferView::from_slice(if i == 0 { &src } else { &weights }),
    });
    let ty = &g.output_descriptors()[0];
    let download = ty.byte_size(rows).unwrap();
    let upload = 4 * (src.len() + weights.len());
    let budget = upload + download;
    let mut reference = vec![f32::NAN; download / 4];
    let mut actual = reference.clone();
    let mut session = DeviceSession::new(gpu);
    session.set_profiling(true);
    let mut medians = [0; 2];
    let mut cpu_peak = 0;
    for (i, dst) in [&mut reference, &mut actual].into_iter().enumerate() {
        let mut out = [TensorBatchOutput {
            descriptor: ty.clone(),
            rows,
            data: MutableBufferView::from_slice(dst),
        }];
        let mut times = Vec::new();
        reset_peaks();
        for trial in 0..14 {
            let start = Instant::now();
            if i == 0 {
                execute(&g, &inputs, &mut out).unwrap();
            } else {
                session.execute(&g, &inputs, &[], &mut out, budget).unwrap();
            }
            if trial >= 3 {
                times.push(start.elapsed().as_nanos());
            }
            if i == 1 && trial == 0 {
                let profile = session.profile();
                assert_eq!(profile.len(), 1);
                assert!(
                    profile[0].on_device && profile[0].shared_cpu_rows == 0,
                    "{case}: {profile:?}"
                );
                session.set_profiling(false);
            }
        }
        if i == 0 {
            cpu_peak = budget + peak(Space::Host);
        }
        times.sort_unstable();
        medians[i] = times[times.len() / 2];
    }
    let r = session.resources();
    assert_eq!(
        (r.uploaded_bytes, r.downloaded_bytes, r.peak_bytes),
        (upload, download, budget)
    );
    let mut max_error = 0f32;
    let mut squared = 0.;
    let mut norm = 0.;
    for (j, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
        let error = (a - b).abs();
        assert!(error <= 1e-5 + 1e-5 * b.abs(), "{case} [{j}] {a} vs {b}");
        max_error = max_error.max(error);
        squared += f64::from(error).powi(2);
        norm += f64::from(b).powi(2);
    }
    let shape = |s: &[usize]| s.iter().map(usize::to_string).collect::<Vec<_>>().join("x");
    let [cpu, device] = medians;
    println!(
        "conv,{case},{rows},{},{},{},{card},{cpu},{device},{upload},{download},{cpu_peak},{},{max_error},{}",
        shape(input),
        shape(&filter),
        shape(&ty.shape),
        r.peak_bytes,
        (squared / norm).sqrt()
    );
}

#[test]
#[ignore = "requires hardware"]
fn compare_conv2d() {
    let gpu = &mut Device::new().unwrap();
    measure(gpu, "tiny", 1, &[1, 9, 11], [1, 1, 3, 3], "", false);
    for (name, k) in [("point", 1), ("local", 3), ("wide", 5)] {
        let p = k / 2;
        measure(
            gpu,
            name,
            1,
            &[4, 64, 64],
            [8, 4, k, k],
            &format!("{p} {p} {p} {p} 1 1 1 1 1"),
            false,
        );
    }
    measure(
        gpu,
        "images",
        2,
        &[2, 3, 63, 95],
        [5, 3, 3, 2],
        "1 2 0 1 2 1 2 1 1",
        false,
    );
    measure(
        gpu,
        "groups",
        3,
        &[8, 47, 65],
        [12, 2, 3, 3],
        "2 1 1 2 1 2 1 2 4",
        true,
    );
    measure(
        gpu,
        "depthwise",
        1,
        &[16, 128, 128],
        [16, 1, 5, 5],
        "2 2 2 2 1 1 1 1 16",
        false,
    );
    measure(
        gpu,
        "large",
        1,
        &[8, 128, 192],
        [16, 8, 3, 3],
        "1 1 1 1 1 1 1 1 1",
        false,
    );
}

#[test]
#[ignore = "requires hardware"]
fn shared_input_and_skipped_padding() {
    let gpu = &mut Device::new().unwrap();
    let graph: Graph =
        "(graph (shared x Float32) (per_row w Float32) (output (conv2d x w 0 0 1 0 1 1 1 1 1)))"
            .parse()
            .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [1, 1, 1]),
        TensorDescriptor::new(DType::Float32, [1, 1, 1, 2]),
    ];
    let g = graph.resolve(&types).unwrap();
    let weights = [f32::NAN, 3., f32::INFINITY, 4.];
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 2,
        is_constant: i == 0,
        data: BufferView::from_slice(if i == 0 { &[2.][..] } else { &weights[..] }),
    });
    let mut session = DeviceSession::new(gpu);
    session.set_profiling(true);
    let mut y = [0f32; 2];
    session
        .execute(
            &g,
            &inputs,
            &[],
            &mut [TensorBatchOutput {
                descriptor: types[0].clone(),
                rows: 2,
                data: MutableBufferView::from_slice(&mut y),
            }],
            1024,
        )
        .unwrap();
    assert!(session.profile()[0].on_device);
    assert_eq!(y, [6., 8.]);
}
