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
    op: &str,
    rows: usize,
    input: &[usize],
    axis: usize,
    count: usize,
) {
    let shared = matches!(case, "tiny" | "rows");
    let card = if shared { "shared" } else { "per_row" };
    let graph: Graph = format!(
        "(graph (per_row x Float32) ({card} ids UInt32) (per_row updates Float32)
         (output ({op} x ids updates {axis})))"
    )
    .parse()
    .unwrap();
    let mut shape = input.to_vec();
    shape[axis] = count;
    let types = [
        TensorDescriptor::new(DType::Float32, input),
        TensorDescriptor::new(DType::UInt32, [count]),
        TensorDescriptor::new(DType::Float32, shape),
    ];
    let g = graph.resolve(&types).unwrap();
    let (base, indices, updates) = if case == "tiny" {
        // Sequential addition at index 1 gives (2^24 + 1) - 2^24 + 3 = 3
        // in Float32. Combining the updates before adding the base gives 4.
        (
            vec![2., 16777216., 4., 5.],
            vec![1, 4, 1, u32::MAX, 3, 1],
            vec![1., 99., -16777216., 99., 7., 3.],
        )
    } else {
        let ids = (0..if shared { 1 } else { rows })
            .flat_map(|r| {
                (0..count).map(move |j| match j {
                    0 => u32::MAX,
                    1 => input[axis] as u32,
                    2 => 0,
                    3 => input[axis] as u32 - 1,
                    _ => ((j / 2 * 11 + 3 * r) % input[axis]) as u32,
                })
            })
            .collect();
        (
            data(types[0].byte_size(rows).unwrap() / 4, 123456),
            ids,
            data(types[2].byte_size(rows).unwrap() / 4, 76543),
        )
    };
    let inputs = [0, 1, 2].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1 && shared,
        data: match i {
            0 => BufferView::from_slice(&base),
            1 => BufferView::from_slice(&indices),
            _ => BufferView::from_slice(&updates),
        },
    });
    let ty = &g.output_descriptors()[0];
    assert_eq!(ty, &types[0]);
    let download = ty.byte_size(rows).unwrap();
    let upload = 4 * (base.len() + indices.len() + updates.len());
    let budget = upload + download;
    let mut reference = vec![f32::NAN; download / 4];
    let mut actual = reference.clone();
    let mut session = DeviceSession::new(gpu);
    session.set_profiling(true);
    let mut medians = [0; 2];
    let mut cpu_peak = 0;
    for (i, dst) in [&mut reference, &mut actual].into_iter().enumerate() {
        let mut first = vec![0f32; dst.len()];
        let mut times = Vec::new();
        reset_peaks();
        for trial in 0..14 {
            dst.fill(f32::NAN);
            let mut out = [TensorBatchOutput {
                descriptor: ty.clone(),
                rows,
                data: MutableBufferView::from_slice(dst),
            }];
            let start = Instant::now();
            if i == 0 {
                execute(&g, &inputs, &mut out).unwrap();
            } else {
                session.execute(&g, &inputs, &[], &mut out, budget).unwrap();
            }
            if trial >= 3 {
                times.push(start.elapsed().as_nanos());
            }
            if trial == 0 {
                first.copy_from_slice(dst);
            } else {
                assert!(
                    dst.iter()
                        .zip(&first)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{case} {op}: nondeterministic execution"
                );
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
    if case == "tiny" {
        let expected = if op == "scatter" {
            [2., 3., 4., 7.]
        } else {
            [2., 3., 4., 12.]
        };
        assert_eq!(reference, expected);
    }
    let mut max_error = 0f32;
    for (j, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{case} {op} [{j}] {a} vs {b}");
        max_error = max_error.max((a - b).abs());
    }
    let shape = input
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let [cpu, device] = medians;
    println!(
        "scatter,{case},{op},{rows},{shape},{axis},{count},{card},{cpu},{device},{upload},{download},{cpu_peak},{},{max_error}",
        r.peak_bytes,
    );
}

#[test]
#[ignore = "requires hardware"]
fn compare_scatter() {
    let gpu = &mut Device::new().unwrap();
    for op in ["scatter", "scatter_add"] {
        measure(gpu, "tiny", op, 1, &[4], 0, 6);
        measure(gpu, "rows", op, 2, &[128, 512], 0, 32);
        measure(gpu, "middle", op, 3, &[7, 33, 65], 1, 45);
        measure(gpu, "last", op, 4, &[128, 64], 1, 16);
    }
}

#[test]
#[ignore = "requires hardware"]
fn shared_base_and_updates_with_per_row_destinations() {
    let graph: Graph = "(graph (shared x Float32) (per_row i UInt32) (shared u Float32)
      (output (scatter x i u 1) (scatter_add x i u 1)))"
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [2, 3]),
        TensorDescriptor::new(DType::UInt32, [2]),
        TensorDescriptor::new(DType::Float32, [2, 2]),
    ];
    let base = [1f32, 2., 3., 4., 5., 6.];
    let indices = [0u32, 0, 2, 1];
    let updates = [10f32, 20., 30., 40.];
    let data = [
        BufferView::from_slice(&base),
        BufferView::from_slice(&indices),
        BufferView::from_slice(&updates),
    ];
    let inputs = [0, 1, 2].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows: 2,
        is_constant: i != 1,
        data: data[i],
    });
    let resolved = graph.resolve(&types).unwrap();
    let mut replaced = [0f32; 12];
    let mut added = [0f32; 12];
    let mut outputs = [&mut replaced, &mut added].map(|v| TensorBatchOutput {
        descriptor: types[0].clone(),
        rows: 2,
        data: MutableBufferView::from_slice(v),
    });
    let mut device = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut device);
    session.set_profiling(true);
    session
        .execute(&resolved, &inputs, &[], &mut outputs, 1024)
        .unwrap();
    assert_eq!(session.profile().len(), 2);
    assert!(
        session
            .profile()
            .iter()
            .all(|p| p.on_device && p.shared_cpu_rows == 0)
    );
    assert_eq!(
        replaced,
        [20., 2., 3., 40., 5., 6., 1., 20., 10., 4., 40., 30.]
    );
    assert_eq!(
        added,
        [31., 2., 3., 74., 5., 6., 1., 22., 13., 4., 45., 36.]
    );
}
