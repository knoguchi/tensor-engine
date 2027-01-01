//! Check both sides of a reduction against CPU and ordinary GPU expression fusion.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{DeviceSession, execute};

fn check(
    device: &mut Device,
    source: &str,
    rows: usize,
    data: &[(Vec<usize>, Vec<f32>)],
    expected_dispatches: u64,
) {
    let graph: Graph = source.parse().unwrap();
    let types: Vec<_> = data
        .iter()
        .map(|(shape, _)| TensorDescriptor::new(DType::Float32, shape.clone()))
        .collect();
    let resolved = graph.resolve(&types).unwrap();
    let inputs: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, (_, v))| TensorBatch {
            descriptor: types[i].clone(),
            rows,
            is_constant: i != 0,
            data: BufferView::from_slice(v),
        })
        .collect();
    let mut run = |mode: Option<bool>| {
        let mut values: Vec<_> = resolved
            .output_descriptors()
            .iter()
            .map(|d| vec![0f32; d.byte_size(rows).unwrap() / 4])
            .collect();
        let mut outputs: Vec<_> = resolved
            .output_descriptors()
            .iter()
            .zip(&mut values)
            .map(|(d, v)| TensorBatchOutput {
                descriptor: d.clone(),
                rows,
                data: MutableBufferView::from_slice(v),
            })
            .collect();
        if let Some(enabled) = mode {
            let before = device.reduction_dispatches();
            #[cfg(target_os = "linux")]
            let cones = Cones::new(&graph).with_reduction_fusion(enabled);
            let mut session = DeviceSession::new(device);
            #[cfg(target_os = "linux")]
            session.set_fusion(Expressions::new(&cones));
            #[cfg(target_os = "macos")]
            session.set_fusion(Expressions::new(&resolved, rows).with_reduction_fusion(enabled));
            session.set_profiling(true);
            session
                .execute(&resolved, &inputs, &[], &mut outputs, 1 << 27)
                .unwrap();
            let profile = session.profile();
            assert!(
                profile
                    .iter()
                    .all(|step| step.on_device && step.shared_cpu_rows == 0),
                "{profile:?}"
            );
            let expected = if enabled { expected_dispatches } else { 0 };
            assert_eq!(
                profile
                    .iter()
                    .any(|step| step.fused == Some("ReductionExpression")),
                expected > 0,
                "{profile:?}"
            );
            if expected > 0 {
                assert_eq!(profile.len(), 1, "{profile:?}");
            }
            assert_eq!(
                session.device().reduction_dispatches() - before,
                expected,
                "{profile:?}"
            );
        } else {
            execute(&resolved, &inputs, &mut outputs).unwrap();
        }
        values.into_iter().flatten().collect::<Vec<_>>()
    };
    let cpu = run(None);
    let baseline = run(Some(false));
    let actual = run(Some(true));
    for (i, (&a, &b)) in actual.iter().zip(&baseline).enumerate() {
        for reference in [b, cpu[i]] {
            assert!(
                if reference.is_nan() {
                    a.is_nan()
                } else if reference.is_infinite() {
                    a == reference
                } else {
                    (a - reference).abs() <= 2e-5 * (1. + reference.abs())
                },
                "{source}: index {i}, {a} vs {reference}"
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn reduction_inverse_rms_across_dispatch_boundaries() {
    let mut device = Device::new().unwrap();
    for width in [7, 32, 256, 257, 4097] {
        let rows = 3;
        let x = (0..rows * 5 * width)
            .map(|i| ((i % 13) as f32 - 6.) / 8.)
            .collect();
        // The reciprocal and square root must execute only after the final
        // sum, including the partial sums of the split CUDA kernel.
        check(
            &mut device,
            &format!(
                "(graph (per_row x Float32)
            (output (reciprocal (sqrt (add 0.0001 (mul (reduce_sum (mul x x) 1) {:?}))))))",
                1. / width as f64
            ),
            rows,
            &[(vec![5, width], x)],
            if cfg!(target_os = "linux") && width > 2048 {
                2
            } else {
                1
            },
        );
    }
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn reduction_shared_gate_middle_axis_and_visible_sum() {
    let mut device = Device::new().unwrap();
    let data = [
        (
            vec![2, 37, 3],
            (0..4 * 2 * 37 * 3).map(|i| (i % 11) as f32 / 8.).collect(),
        ),
        (vec![2, 1, 3], vec![-2., 0., 0.5, 1., 2., 3.]),
        (vec![3], vec![0.25, -0.5, 1.]),
    ];
    for exposed in [false, true] {
        let extra = if exposed { "s" } else { "" };
        check(
            &mut device,
            &format!(
                "(graph (per_row x Float32) (shared gate Float32) (shared bias Float32)
            (let* ((s (reduce_sum (mul x x) 1))) (output (add (mul gate s) bias) {extra})))"
            ),
            4,
            &data,
            u64::from(!exposed),
        );
    }
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn reduction_field_diagnostic_non_finite_values() {
    let mut device = Device::new().unwrap();
    let mut x = vec![1.; 33 * 5];
    x[0] = f32::INFINITY;
    x[1] = f32::NEG_INFINITY;
    x[2] = f32::NAN;
    x[3] = f32::INFINITY;
    x[8] = f32::NEG_INFINITY;
    check(
        &mut device,
        "(graph (per_row x Float32) (output (mul (reduce_sum x 0) -2.0)))",
        1,
        &[(vec![33, 5], x)],
        1,
    );
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn cancellation_and_sum_reused_in_the_consumer() {
    let mut device = Device::new().unwrap();
    check(
        &mut device,
        "(graph (per_row x Float32) (let* ((s (reduce_sum x 1))) (output (add s s))))",
        1,
        &[(
            vec![2, 4],
            vec![1e8, 1., -1e8, 0., f32::MAX, f32::MAX, -f32::MAX, -f32::MAX],
        )],
        1,
    );
}
