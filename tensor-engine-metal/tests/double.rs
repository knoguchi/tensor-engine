#![cfg(target_os = "macos")]
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

fn input<'a>(shape: &[usize], values: &'a [f64]) -> TensorBatch<'a> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float64, shape),
        data: BufferView::from_slice(values),
        rows: 1,
        is_constant: false,
    }
}
fn output<'a>(desc: &TensorDescriptor, values: &'a mut [f64]) -> TensorBatchOutput<'a> {
    TensorBatchOutput {
        descriptor: desc.clone(),
        data: MutableBufferView::from_slice(values),
        rows: 1,
    }
}

// Time complete host calls. Profile a separate warm-up to verify placement.
fn check(device: &mut Device, expr: &str, inputs: &[TensorBatch<'_>], measure: bool) {
    let y = if inputs.len() == 2 {
        "(per_row y Float64)"
    } else {
        ""
    };
    let graph: Graph = format!("(graph (per_row x Float64) {y} (output {expr}))")
        .parse()
        .unwrap();
    let g = graph
        .resolve(
            &inputs
                .iter()
                .map(|x| x.descriptor.clone())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let desc = &g.output_descriptors()[0];
    let mut reference = vec![0.; desc.byte_size(1).unwrap() / 8];
    let mut actual = reference.clone();
    let mut session = DeviceSession::new(device);
    session.set_profiling(true);
    let mut times = [vec![], vec![]];
    for rep in 0..if measure { 12 } else { 1 } {
        for metal in [rep % 2 != 0, rep % 2 == 0] {
            let mut out = [output(
                desc,
                if metal { &mut actual } else { &mut reference },
            )];
            let t = Instant::now();
            if metal {
                session.execute(&g, inputs, &[], &mut out, 1 << 29).unwrap();
            } else {
                execute(&g, inputs, &mut out).unwrap();
            }
            let ns = t.elapsed().as_nanos();
            if rep > 0 {
                times[metal as usize].push(ns);
            }
        }
        if rep == 0 {
            assert!(!session.profile().is_empty());
            assert!(
                session
                    .profile()
                    .iter()
                    .all(|p| p.on_device && p.shared_cpu_rows == 0),
                "{expr} {:?}",
                session.profile()
            );
            session.set_profiling(false);
        }
    }
    let r = session.resources();
    let upload: usize = inputs
        .iter()
        .map(|x| x.descriptor.byte_size(1).unwrap())
        .sum();
    assert_eq!(
        (r.uploaded_bytes, r.downloaded_bytes),
        (upload, actual.len() * 8)
    );
    let mut max = 0f64;
    let mut different = 0;
    for (i, (&a, &b)) in reference.iter().zip(&actual).enumerate() {
        if a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()) {
            continue;
        }
        different += 1;
        max = max.max((a - b).abs());
        assert!(
            expr.contains("matmul")
                && a.is_finite()
                && b.is_finite()
                && (a - b).abs() <= 1e-12 * (1. + a.abs()),
            "{expr} {i}: {a:e} vs {b:e} bits {:016x} {:016x}",
            a.to_bits(),
            b.to_bits()
        );
    }
    if measure {
        for v in &mut times {
            v.sort_unstable();
        }
        let shape = inputs[0]
            .descriptor
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        println!(
            "fp64,{expr},{shape},{},{},{},{},{},{different},{max:e}",
            actual.len(),
            times[0][5],
            times[1][5],
            r.uploaded_bytes,
            r.downloaded_bytes
        );
    }
}
fn random(n: usize, mut seed: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            f64::from_bits(seed)
        })
        .collect()
}
#[test]
fn edge_cases() {
    let mut gpu = Device::new().unwrap();
    let edge = [
        0.,
        -0.,
        1.,
        -1.,
        f64::EPSILON,
        f64::EPSILON / 2.,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(2),
        f64::from_bits((1 << 52) - 1),
        -f64::from_bits(1),
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.5,
        1.5,
        2.,
        f64::from_bits(1f64.to_bits() + 1),
    ];
    let mut a = random(65536, 193);
    let mut b = random(65536, 491);
    for x in edge {
        for y in edge {
            a.push(x);
            b.push(y);
        }
    }
    check(
        &mut gpu,
        "(sub 1.0 x)",
        &[input(&[3], &[1., 2., 3.])],
        false,
    );
    let pair = [input(&[a.len()], &a), input(&[b.len()], &b)];
    for op in ["add", "sub", "mul"] {
        check(&mut gpu, &format!("({op} x y)"), &pair, false);
    }
    let v: Vec<_> = edge.into_iter().cycle().take(37 * 19).collect();
    for op in ["reduce_sum", "reduce_min", "reduce_max", "reduce_prod"] {
        for axis in 0..2 {
            check(
                &mut gpu,
                &format!("({op} x {axis})"),
                &[input(&[37, 19], &v)],
                false,
            );
        }
    }
    check(
        &mut gpu,
        "(sub x y)",
        &[input(&[2, 1], &[1., 3.]), input(&[3], &[1., 2., 3.])],
        false,
    );
    check(
        &mut gpu,
        "(matmul x y)",
        &[input(&[2, 2, 3], &[1.; 12]), input(&[3, 2], &[0.5; 6])],
        false,
    );
}
#[test]
fn direct_product() {
    let gpu = Device::new().unwrap();
    let mut a = input(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    a.is_constant = true;
    a.rows = 2;
    let mut b = input(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    b.is_constant = true;
    b.rows = 2;
    let w = gpu.upload(&b).unwrap();
    let ty = TensorDescriptor::new(DType::Float64, [2, 2]);
    let mut result = [0.; 8];
    let mut out = output(&ty, &mut result);
    out.rows = 2;
    gpu.matmul(&a, &w, &mut out).unwrap();
    assert_eq!(result, [22., 28., 49., 64., 22., 28., 49., 64.]);
}
#[test]
#[ignore = "M4 Pro timing sweep"]
fn measure() {
    let mut gpu = Device::new().unwrap();
    for n in [32, 128, 256, 512] {
        let make = |seed| {
            random(n * n, seed)
                .into_iter()
                .map(|x| (x.to_bits() as i64 as f64) / (i64::MAX as f64))
                .collect::<Vec<_>>()
        };
        let a = make(11);
        let b = make(31);
        let pair = [input(&[n, n], &a), input(&[n, n], &b)];
        for expr in [
            "(add x y)",
            "(sub x y)",
            "(mul x y)",
            "(matmul x y)",
            "(reduce_sum (mul x y) 1)",
        ] {
            check(&mut gpu, expr, &pair, true);
        }
        for expr in [
            "(reduce_sum x 1)",
            "(reduce_min x 0)",
            "(reduce_max x 0)",
            "(reduce_prod x 1)",
        ] {
            check(&mut gpu, expr, &pair[..1], true);
        }
    }
}

// [c, a] dot [1, b] exercises the single rounding of a*b+c. Compare
// directly with mul_add even on hosts using an unfused scalar MatMul.
#[test]
fn fused_rounding() {
    let n = 16384;
    let mut a = random(n * 2, 119);
    let mut b = random(n * 2, 193);
    for row in b.as_chunks_mut::<2>().0 {
        row[0] = 1.;
    }
    a[..8].copy_from_slice(&[
        -1.,
        1. + f64::EPSILON,
        -f64::MAX,
        f64::MAX,
        f64::from_bits(1),
        f64::from_bits(1),
        -1.,
        1.,
    ]);
    b[..8].copy_from_slice(&[1., 1. - f64::EPSILON, 1., 2., 1., 0.5, 1., 1.]);
    let graph: Graph = "(graph (per_row x Float64) (per_row y Float64) (output (matmul x y)))"
        .parse()
        .unwrap();
    let inputs = [input(&[n, 1, 2], &a), input(&[n, 2, 1], &b)];
    let g = graph
        .resolve(&inputs.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let mut result = vec![0.; n];
    let mut gpu = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut gpu);
    session
        .prepare_backend(&g, &inputs, 1, 1 << 24)
        .unwrap()
        .execute(
            &inputs,
            &mut [output(&g.output_descriptors()[0], &mut result)],
            true,
        )
        .unwrap();
    for (i, y) in result.into_iter().enumerate() {
        let expected = a[2 * i + 1].mul_add(b[2 * i + 1], 0. + a[2 * i]);
        assert!(
            expected.to_bits() == y.to_bits() || expected.is_nan() && y.is_nan(),
            "{i}: {expected} vs {y}"
        );
    }
}
