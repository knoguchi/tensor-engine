#![cfg(target_os = "macos")]
use std::time::Instant;
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as _, DeviceOp, Operand, execute};

fn median(mut f: impl FnMut()) -> u64 {
    f();
    let mut times = [0; 11];
    for t in &mut times {
        let start = Instant::now();
        f();
        *t = start.elapsed().as_nanos() as u64;
    }
    times.sort_unstable();
    times[5]
}
fn data(n: usize, mut seed: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed as i64 as f64) / (i64::MAX as f64)
        })
        .collect()
}
fn input<'a>(shape: [usize; 2], values: &'a [f64]) -> TensorBatch<'a> {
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
fn graph(expr: &str, arity: usize) -> Graph {
    let y = if arity == 2 {
        "(per_row y Float64)"
    } else {
        ""
    };
    format!("(graph (per_row x Float64) {y} (output {expr}))")
        .parse()
        .unwrap()
}
fn baseline(expr: &str, n: usize) -> Option<Vec<&'static str>> {
    let shape = format!("{n}x{n}");
    include_str!("../../benchmarks/performance/cross-platform/metal-f64.csv")
        .lines()
        .map(|l| l.split(',').collect::<Vec<_>>())
        .find(|r| r[0] == expr && r[1] == shape)
}
fn calibrate_op(
    gpu: &mut Device,
    kind: &str,
    expr: &str,
    inputs: &[TensorBatch<'_>],
    shape: [usize; 3],
    saved: Option<u64>,
) {
    let graph = graph(expr, inputs.len());
    let g = graph
        .resolve(
            &inputs
                .iter()
                .map(|x| x.descriptor.clone())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let id = graph.outputs()[0];
    let desc = g.descriptor(id).unwrap();
    let operands = inputs
        .iter()
        .map(|x| Operand {
            descriptor: &x.descriptor,
            offset: 0,
            is_constant: false,
            is_converted: false,
        })
        .collect::<Vec<_>>();
    let op = DeviceOp {
        id,
        node: g.node(id),
        operands: &operands,
        output: desc,
        rows: 1,
    };
    let buffers = inputs
        .iter()
        .map(|x| gpu.upload(x.data).unwrap())
        .collect::<Vec<_>>();
    let refs = buffers.iter().collect::<Vec<_>>();
    let mut v = vec![0.; desc.byte_size(1).unwrap() / 8];
    let cpu = saved
        .unwrap_or_else(|| median(|| execute(&g, inputs, &mut [output(desc, &mut v)]).unwrap()));
    let resident = median(|| {
        for _ in 0..8 {
            drop(gpu.enqueue(&op, &refs).unwrap());
        }
        gpu.finish().unwrap();
    }) / 8;
    if shape == [1, 1, 1] && kind == "Add" {
        let one = median(|| drop(gpu.compute(&op, &refs).unwrap()));
        println!("cal,Fence,0,0,0,0,{}", one.saturating_sub(resident));
    }
    let [m, k, n] = shape;
    println!("cal,{kind},{m},{k},{n},{cpu},{resident}");
}

const BINARY: [(&str, &str); 3] = [
    ("Add", "(add x y)"),
    ("Sub", "(sub x y)"),
    ("Mul", "(mul x y)"),
];
const REDUCE: [(&str, &str); 4] = [
    ("Sum", "reduce_sum"),
    ("Min", "reduce_min"),
    ("Max", "reduce_max"),
    ("Prod", "reduce_prod"),
];
const MM: &str = "(matmul x y)";
const RECT: [[usize; 3]; 4] = [
    [32, 512, 64],
    [512, 64, 512],
    [64, 512, 1024],
    [1024, 32, 1024],
];

#[test]
#[ignore = "regenerate the M4 Pro software Float64 profile"]
fn calibrate() {
    let mut gpu = Device::new().unwrap();
    for bytes in [
        8, 256, 1024, 4096, 8192, 32768, 131072, 524288, 2097152, 8388608, 33554432,
    ] {
        let v = vec![42u8; bytes];
        let up = median(|| {
            drop(
                tensor_engine_runtime::Device::upload(&mut gpu, BufferView::from_slice(&v))
                    .unwrap(),
            )
        });
        let buf =
            tensor_engine_runtime::Device::upload(&mut gpu, BufferView::from_slice(&v)).unwrap();
        let mut out = vec![0; bytes];
        let down = median(|| gpu.download(&buf, &mut out).unwrap());
        assert_eq!(v, out);
        println!("cal,Copy,{bytes},0,0,{up},{down}");
    }
    for n in [1, 32, 128, 256, 512, 1024, 2048] {
        let a = data(n * n, 11);
        let b = data(n * n, 31);
        let inputs = [input([n, n], &a), input([n, n], &b)];
        let saved = |expr: &str| baseline(expr, n).map(|r| r[3].parse().unwrap());
        for (kind, expr) in BINARY {
            calibrate_op(&mut gpu, kind, expr, &inputs, [n * n, 1, 1], saved(expr));
        }
        if n <= 512 {
            calibrate_op(&mut gpu, "MatMul", MM, &inputs, [n, n, n], saved(MM));
        }
        for (kind, op) in REDUCE {
            for axis in 0..=usize::from(n != 1) {
                let shape = if axis == 0 { [1, n, n] } else { [n, n, 1] };
                let expr = format!("({op} x {axis})");
                calibrate_op(&mut gpu, kind, &expr, &inputs[..1], shape, saved(&expr));
            }
        }
    }
    for [m, k, n] in RECT {
        let a = data(m * k, 11);
        let b = data(k * n, 31);
        calibrate_op(
            &mut gpu,
            "MatMul",
            MM,
            &[input([m, k], &a), input([k, n], &b)],
            [m, k, n],
            None,
        );
    }
}

const BUDGET: usize = 512 << 20;

fn run(gpu: &mut Device, expr: &str, inputs: &[TensorBatch<'_>], baseline: Option<Vec<&str>>) {
    use tensor_engine_runtime::DeviceSession;
    let graph = graph(expr, inputs.len());
    let g = graph
        .resolve(
            &inputs
                .iter()
                .map(|x| x.descriptor.clone())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let desc = &g.output_descriptors()[0];
    let mut expected = vec![0.; desc.byte_size(1).unwrap() / 8];
    execute(&g, inputs, &mut [output(desc, &mut expected)]).unwrap();
    let mut actual = expected.clone();
    let mut measure = |mut session: DeviceSession<'_, Device>| {
        session.set_profiling(true);
        session
            .execute(&g, inputs, &[], &mut [output(desc, &mut actual)], BUDGET)
            .unwrap();
        let placement: String = session
            .profile()
            .iter()
            .map(|s| if s.on_device { 'G' } else { 'C' })
            .collect();
        assert!(!placement.is_empty());
        let stats = session.resources();
        session.set_profiling(false);
        let ns = median(|| {
            session
                .execute(&g, inputs, &[], &mut [output(desc, &mut actual)], BUDGET)
                .unwrap()
        });
        let r = session.resources();
        assert_eq!(
            (r.uploaded_bytes, r.downloaded_bytes),
            (stats.uploaded_bytes, stats.downloaded_bytes)
        );
        for (a, b) in expected.iter().zip(&actual) {
            assert!(
                (a - b).abs() <= 1e-12 * (1. + a.abs()),
                "{expr}: {a} vs {b}"
            );
        }
        (ns, stats.uploaded_bytes, stats.downloaded_bytes, placement)
    };
    let source = if baseline.is_some() {
        "186"
    } else {
        "capacity"
    };
    let (old, up, down, path) = match baseline {
        Some(r) => (
            r[4].parse().unwrap(),
            r[5].parse().unwrap(),
            r[6].parse().unwrap(),
            "G".repeat(expr.matches('(').count()),
        ),
        None => measure(DeviceSession::new(gpu)),
    };
    let (ns, u, d, auto) = measure(gpu.automatic_session());
    let shape = inputs
        .iter()
        .map(|x| {
            x.descriptor
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("x")
        })
        .collect::<Vec<_>>()
        .join("+");
    println!("result,{source},{expr},{shape},{old},{ns},{up},{down},{u},{d},{path},{auto}");
}

#[test]
#[ignore = "M4 Pro timing sweep against saved #186 data"]
fn compare() {
    let mut gpu = Device::new().unwrap();
    for n in [32, 128, 256, 512] {
        let a = data(n * n, 11);
        let b = data(n * n, 31);
        let inputs = [input([n, n], &a), input([n, n], &b)];
        for expr in [
            "(add x y)",
            "(sub x y)",
            "(mul x y)",
            MM,
            "(reduce_sum (mul x y) 1)",
            "(reduce_sum x 1)",
            "(reduce_min x 0)",
            "(reduce_max x 0)",
            "(reduce_prod x 1)",
        ] {
            let arity = if expr.contains('y') { 2 } else { 1 };
            run(
                &mut gpu,
                expr,
                &inputs[..arity],
                Some(baseline(expr, n).unwrap()),
            );
        }
    }
    for [m, k, n] in RECT.into_iter().chain([[96, 384, 192], [768, 128, 256]]) {
        let a = data(m * k, 11);
        let b = data(k * n, 31);
        run(&mut gpu, MM, &[input([m, k], &a), input([k, n], &b)], None);
    }
    for n in [512, 1024, 2048] {
        let a = data(n * n, 11);
        let b = data(n * n, 31);
        let inputs = [input([n, n], &a), input([n, n], &b)];
        for expr in [
            "(add (mul x y) (sub x y))",
            "(reduce_sum (mul (add x y) (sub x y)) 1)",
            "(mul (add (mul (sub (add x y) y) x) y) x)",
        ] {
            run(&mut gpu, expr, &inputs, None);
        }
    }
}

#[test]
fn transfers_fence_and_budget_change_the_cut() {
    use tensor_engine_runtime::{CostModel, DeviceSession, Float64Op};
    let mut gpu = Device::new().unwrap();
    let x = [1.; 16];
    let inputs = [input([4, 4], &x)];
    let mut costs = CostModel::default();
    costs.float64_operation(Float64Op::Add, [16, 1, 1], 100, 20);
    costs.float64_operation(Float64Op::Mul, [16, 1, 1], 1, 500);
    costs.float64_fence(60);
    for size in [64, 192] {
        costs.upload(size, 25);
        costs.download(size, 25);
    }
    let mut session = DeviceSession::new(&mut gpu);
    session.set_cost_model(Some(costs.into()));
    session.set_profiling(true);
    for (expr, budget, path, bytes, expected) in [
        ("(add x x)", BUDGET, "C", 0, 2.),
        ("(add x 1)", BUDGET, "CC", 0, 2.),
        ("(add (add x x) x)", BUDGET, "GG", 128, 3.),
        ("(add (add x x) x)", 128, "CC", 0, 3.),
        ("(mul (add (add x x) x) x)", BUDGET, "GGC", 128, 3.),
    ] {
        let graph = graph(expr, 1);
        let g = graph.resolve(&[inputs[0].descriptor.clone()]).unwrap();
        let mut result = [0.; 16];
        session
            .execute(
                &g,
                &inputs,
                &[],
                &mut [output(&g.output_descriptors()[0], &mut result)],
                budget,
            )
            .unwrap();
        assert_eq!(result, [expected; 16]);
        let actual: String = session
            .profile()
            .iter()
            .map(|p| if p.on_device { 'G' } else { 'C' })
            .collect();
        assert_eq!(actual, path);
        let r = session.resources();
        assert_eq!((r.uploaded_bytes, r.downloaded_bytes), (bytes, bytes));
    }
}

#[test]
fn reference_profile_splits_the_reduction() {
    use tensor_engine_runtime::DeviceSession;
    let mut gpu = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut gpu);
    session.set_cost_model(Some(tensor_engine_metal::m4_pro_float64_costs()));
    session.set_profiling(true);
    let n = 1024;
    let a = vec![2.; n * n];
    let b = vec![1.; n * n];
    let inputs = [input([n, n], &a), input([n, n], &b)];
    let graph = graph("(reduce_sum (mul (add x y) (sub x y)) 1)", 2);
    let g = graph
        .resolve(&inputs.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let mut result = vec![0.; n];
    session
        .execute(
            &g,
            &inputs,
            &[],
            &mut [output(&g.output_descriptors()[0], &mut result)],
            BUDGET,
        )
        .unwrap();
    assert!(result.iter().all(|&x| x == 3072.));
    assert_eq!(
        session
            .profile()
            .iter()
            .map(|p| p.on_device)
            .collect::<Vec<_>>(),
        [true, true, true, false]
    );
    let stats = session.resources();
    assert_eq!(
        (stats.uploaded_bytes, stats.downloaded_bytes),
        (16 << 20, 8 << 20)
    );
}
