//! CPU oracle and synchronous device calls, including upload and download.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

fn bind<'a>(
    types: &[TensorDescriptor],
    rows: usize,
    data: &'a mut [Vec<f32>],
) -> Vec<TensorBatchOutput<'a>> {
    types
        .iter()
        .zip(data)
        .map(|(ty, v)| TensorBatchOutput {
            descriptor: ty.clone(),
            rows,
            data: MutableBufferView::from_slice(v),
        })
        .collect()
}

fn check(expected: &[Vec<f32>], actual: &[Vec<f32>]) {
    assert_eq!(expected.len(), actual.len());
    for (i, (left, right)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(left.len(), right.len());
        for (j, (&a, &b)) in left.iter().zip(right).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "output {i} element {j}: {a} vs {b}"
            );
        }
    }
}

fn compare(device: &mut Device, case: &str, body: &str, rows: usize, m: usize, n: usize) {
    let graph: Graph = format!("(graph (per_row x Float32) (shared w Float32) {body})")
        .parse()
        .unwrap();
    let types = [
        TensorDescriptor::new(DType::Float32, [m, n]),
        TensorDescriptor::new(DType::Float32, [n]),
    ];
    let original = graph.resolve(&types).unwrap();
    let optimized = original.optimized().unwrap();
    let after = optimized.resolve(&types).unwrap();
    let descriptors = original.output_descriptors();
    assert_eq!(descriptors, after.output_descriptors());
    let mut x: Vec<f32> = (0..rows * m * n)
        .map(|i| ((i * 13 % 101) as f32 - 50.) / 16.)
        .collect();
    x[..6].copy_from_slice(&[0., -0., f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.]);
    let mut w: Vec<f32> = (0..n).map(|i| ((i * 17 % 29) as f32 - 14.) / 8.).collect();
    w[..6].copy_from_slice(&[0., -0., 0., 0., 1., 1.]);
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: i == 1,
        data: BufferView::from_slice(if i == 0 { &x } else { &w }),
    });
    let mut oracle: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![f32::NAN; ty.byte_size(rows).unwrap() / 4])
        .collect();
    execute(
        &original,
        &inputs,
        &mut bind(descriptors, rows, &mut oracle),
    )
    .unwrap();
    let mut actual = oracle.clone();
    for v in &mut actual {
        v.fill(f32::NAN);
    }
    execute(&after, &inputs, &mut bind(descriptors, rows, &mut actual)).unwrap();
    check(&oracle, &actual);

    // No expression fusion provider. The measured maps and transposes each
    // issue one kernel per device step. Profile only the first warmup.
    let mut before: Option<Vec<Vec<f32>>> = None;
    let mut times = [Vec::new(), Vec::new()];
    let mut launches = [0; 2];
    let mut session = DeviceSession::new(device);
    let mut resources = [session.resources(); 2];
    // Alternate order so changes in device load affect both modes.
    for trial in 0..34 {
        for i in [trial % 2, 1 - trial % 2] {
            let (_mode, g) = [("original", &original), ("optimized", &after)][i];
            session.set_profiling(trial == 0);
            for v in &mut actual {
                v.fill(f32::NAN);
            }
            let mut outputs = bind(descriptors, rows, &mut actual);
            #[cfg(target_os = "macos")]
            let count = session.device().dispatch_count();
            let start = Instant::now();
            session
                .execute(g, &inputs, &[], &mut outputs, 1 << 28)
                .unwrap();
            let elapsed = start.elapsed().as_nanos();
            if trial >= 3 {
                times[i].push(elapsed);
            }
            if trial == 0 {
                let profile = session.profile();
                assert!(
                    !profile.is_empty()
                        && profile
                            .iter()
                            .all(|s| s.on_device && s.shared_cpu_rows == 0 && s.fused.is_none()),
                    "{case}: {profile:?}"
                );
                launches[i] = profile.len();
                session.set_profiling(false);
            }
            #[cfg(target_os = "macos")]
            assert_eq!(
                session.device().dispatch_count() - count,
                launches[i] as u64,
                "{case} {_mode}"
            );
            check(&oracle, &actual);
            if let Some(ref result) = before {
                check(result, &actual);
            }
            if trial == 0 && i == 0 {
                before = Some(actual.clone());
            }
            resources[i] = session.resources();
        }
    }
    if case == "control" {
        assert_eq!(launches[1], launches[0]);
    } else {
        assert!(launches[1] < launches[0], "{case}: {launches:?}");
    }
    assert!(resources[1].peak_bytes <= resources[0].peak_bytes);
    // check() rejects even one bit of finite error, so a passing trial has zero error.
    for (i, mode) in ["original", "optimized"].into_iter().enumerate() {
        times[i].sort_unstable();
        let r = resources[i];
        println!(
            "redundant,{case},{rows},{m},{n},{mode},{},{},{},{},{},0",
            times[i][15], launches[i], r.peak_bytes, r.uploaded_bytes, r.downloaded_bytes
        );
    }
}

#[test]
#[ignore = "requires hardware"]
fn compare_redundant_ops() {
    let gpu = &mut Device::new().unwrap();
    for (rows, m, n) in [(1, 7, 17), (8, 64, 65), (4, 256, 512)] {
        for (case, body) in [
            ("branch", "(output (add (abs (add x w)) (abs (add x w))))"),
            ("multiple", "(output (mul x w) (abs (mul x w)) (mul x w))"),
            (
                "inverse",
                "(output (abs (transpose (transpose x 1 0) 1 0)))",
            ),
            ("control", "(output (add x w) (mul x w))"),
        ] {
            compare(gpu, case, body, rows, m, n);
        }
    }
}
