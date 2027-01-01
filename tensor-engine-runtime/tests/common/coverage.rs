//! One operation at a time so adjacent GPU steps cannot hide a CPU fallback.
use tensor_engine_core::{
    DType, Element, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
mod cases;
use cases::{ROWS, input};
use tensor_engine_runtime::{Device, DeviceSession, execute};

fn check(gpu: &mut impl Device, double: bool, expr: &str, inputs: &[TensorBatch<'_>]) {
    let (graph, types) = cases::graph(expr, inputs);
    let source = &graph;
    let g = graph
        .resolve(&types)
        .unwrap_or_else(|e| panic!("{source} {e}"));
    let desc = &g.output_descriptors()[0];
    let copy = ["(slice ", "(concat ", "(transpose ", "(gather "]
        .iter()
        .any(|prefix| expr.starts_with(prefix))
        || (expr.starts_with("(convert ") && desc.dtype == types[0].dtype);
    let software = [
        "(add ",
        "(mul ",
        "(matmul ",
        "(reduce_sum ",
        "(reduce_min ",
        "(reduce_max ",
        "(reduce_prod ",
    ]
    .iter()
    .any(|op| expr.starts_with(op));
    let native = copy
        || software
        || double
        || (desc.dtype != DType::Float64 && types.iter().all(|t| t.dtype != DType::Float64));
    let bytes = desc.byte_size(ROWS).unwrap();
    let mut reference = vec![0u64; bytes.div_ceil(8)];
    let mut actual = reference.clone();
    let mut session = DeviceSession::new(gpu);
    session.set_profiling(true);
    for (device, buf) in [(false, &mut reference), (true, &mut actual)] {
        let mut out = [TensorBatchOutput {
            descriptor: desc.clone(),
            rows: ROWS,
            data: MutableBufferView::from_slice(buf).prefix(bytes),
        }];
        if device {
            session
                .execute(&g, inputs, &[], &mut out, 1 << 24)
                .unwrap_or_else(|e| panic!("{source} {e}"));
        } else {
            execute(&g, inputs, &mut out).unwrap_or_else(|e| panic!("{source} {e}"));
        }
    }
    if !copy && !expr.starts_with("(top_k_") && desc.plain().is_some_and(DType::is_float) {
        let read = |v: &[u64], i: usize| {
            if desc.dtype == DType::Float64 {
                f64::from_bits(v[i])
            } else {
                f32::from_bits((v[i / 2] >> (32 * (i % 2))) as u32) as f64
            }
        };
        let tol = if desc.dtype == DType::Float64 {
            1e-12
        } else {
            1e-5
        };
        for i in 0..bytes / desc.dtype.width() {
            let (a, b) = (read(&reference, i), read(&actual, i));
            assert!(
                (a - b).abs() <= tol * (1. + a.abs()),
                "{source} {i} {a} vs {b}"
            );
        }
    } else {
        assert_eq!(actual, reference, "{source}");
    }
    let profile = session.profile();
    if expr.starts_with("(reshape") {
        assert!(profile.is_empty(), "{source}");
        println!("view {source}");
    } else {
        assert_eq!(profile.len(), 1, "{source}");
        assert!(
            profile
                .iter()
                .all(|p| p.on_device == native && p.shared_cpu_rows == 0),
            "{source} {profile:?}"
        );
        println!("{} {source}", if native { "gpu" } else { "cpu" });
    }
}
pub fn matrix(device: &mut impl Device, double: bool) {
    cases::matrix(|expr, inputs| check(device, double, expr, inputs));
}

pub fn direct(device: &super::Device) {
    macro_rules! product {
        ($ty:ty) => {{
            let values = [<$ty>::MAX, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, <$ty>::MIN];
            let w = input(&values[..6], &[3, 2], true);
            let resident = device.upload(&w).unwrap();
            for shared in [true, false] {
                let x = input(&values[..if shared { 6 } else { 12 }], &[2, 3], shared);
                let mut expected = [0 as $ty; 8];
                let mut actual = expected;
                for (gpu, data) in [(false, &mut expected), (true, &mut actual)] {
                    let mut out = TensorBatchOutput {
                        descriptor: TensorDescriptor::new(<$ty>::DTYPE, [2, 2]),
                        rows: ROWS,
                        data: MutableBufferView::from_slice(data),
                    };
                    if gpu {
                        device.matmul(&x, &resident, &mut out).unwrap();
                    } else {
                        tensor_engine_cpu::matmul(&x, &w, &mut out).unwrap();
                    }
                }
                assert_eq!(actual, expected, "{} shared={shared}", stringify!($ty));
            }
        }};
    }
    product!(i8);
    product!(u8);
    product!(i16);
    product!(u16);
    product!(i32);
    product!(u32);
    product!(i64);
    product!(u64);
}

// Two lines per row. Include ties across tile boundaries, a constant line,
// distinct NaN payloads, signed zeros and doubles that round to the same f32.
pub fn top_k(device: &mut impl Device, double: bool) {
    for (len, k) in [
        (2047, 63),
        (2048, 64),
        (2048, 65),
        (2049, 64),
        (2049, 65),
        (2049, 255),
        (2049, 256),
        (2049, 257),
        (2049, 2049),
        (4096, 1025),
        (4097, 4096),
        (8193, 513),
    ] {
        let data: Vec<f64> = (0..ROWS * 2 * len)
            .map(|i| {
                if i / len == 1 {
                    return 7.;
                }
                if i % len == len - 1 {
                    return 100.;
                }
                match i % 101 {
                    0 => f64::from_bits(0x7ff8000000000000 | i as u64),
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    3 => -0.,
                    4 => 0.,
                    5 => f32::from_bits(1) as f64,
                    6 => 20.,
                    7 => 20. + 1e-13,
                    _ => (i % 19) as f64 - 9.,
                }
            })
            .collect();
        let floats: Vec<_> = data.iter().map(|&x| x as f32).collect();
        println!("length={len} k={k}");
        for op in ["values", "indices"] {
            let body = format!("(top_k_{op} x {k})");
            check(device, double, &body, &[input(&floats, &[2, len], false)]);
            check(device, double, &body, &[input(&data, &[2, len], false)]);
        }
    }
}
