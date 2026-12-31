//! Exercise fusion through the public DeviceSession on a physical Metal device.
#![cfg(target_os = "macos")]
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{DeviceSession, execute};

fn check(source: &str, shapes: &[&[usize]], expected: usize) {
    let graph: Graph = source.parse().unwrap();
    let mut gpu = Device::new().unwrap();
    let rows = 3;
    let data: Vec<Vec<f32>> = shapes
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            (0..shape.iter().product::<usize>() * if i == 0 { rows } else { 1 })
                .map(|j| (j % 23) as f32 / 13. - 0.4)
                .collect()
        })
        .collect();
    let types: Vec<_> = shapes
        .iter()
        .map(|s| TensorDescriptor::new(DType::Float32, *s))
        .collect();
    let g = graph.resolve(&types).unwrap();
    let inputs: Vec<_> = types
        .iter()
        .zip(&data)
        .enumerate()
        .map(|(i, (ty, d))| TensorBatch {
            descriptor: ty.clone(),
            rows,
            is_constant: i != 0,
            data: BufferView::from_slice(d),
        })
        .collect();
    let cache = Expressions::new(&g, rows);
    let mut run = |budget: Option<usize>, fused: bool| {
        let before = gpu.dispatch_count();
        let mut peak = 0;
        let mut values: Vec<_> = g
            .output_descriptors()
            .iter()
            .map(|ty| vec![f32::NAN; ty.byte_size(rows).unwrap() / 4])
            .collect();
        let mut outputs: Vec<_> = g
            .output_descriptors()
            .iter()
            .zip(&mut values)
            .map(|(ty, data)| TensorBatchOutput {
                descriptor: ty.clone(),
                rows,
                data: MutableBufferView::from_slice(data),
            })
            .collect();
        if let Some(n) = budget {
            let mut session = DeviceSession::new(&mut gpu);
            if fused {
                session.set_fusion(&cache);
            }
            session.set_profiling(true);
            session.execute(&g, &inputs, &[], &mut outputs, n).unwrap();
            peak = session.resources().peak_bytes;
            if n > 0 && fused {
                assert_eq!(session.profile().len(), expected);
                assert!(session.profile().iter().all(|op| op.on_device));
                assert!(session.profile().iter().any(|op| op.fused.is_some()));
            }
        } else {
            execute(&g, &inputs, &mut outputs).unwrap();
        }
        (
            values.into_iter().flatten().collect::<Vec<_>>(),
            gpu.dispatch_count() - before,
            peak,
        )
    };
    let reference = run(None, false).0;
    let (baseline, separate, unfused_peak) = run(Some(1 << 20), false);
    for (&x, &y) in baseline.iter().zip(&reference) {
        assert!((x - y).abs() < 1e-5 * (1. + y.abs()));
    }
    for budget in [1 << 20, 0, 1 << 20] {
        let (actual, dispatches, peak) = run(Some(budget), true);
        if budget > 0 {
            eprintln!("dispatches {separate} -> {dispatches}, peak {unfused_peak} -> {peak}");
            assert!(dispatches <= separate);
            if source.contains("matmul") {
                assert_eq!(dispatches, 1);
                // The bias must now be resident during the product.
                assert_eq!(peak, unfused_peak + types[2].byte_size(1).unwrap());
            }
        }
        for (&x, &y) in actual.iter().zip(&reference) {
            assert!((x - y).abs() < 1e-5 * (1. + y.abs()), "{x} vs {y}");
        }
    }
}

#[test]
fn expressions_and_views() {
    check(
        "(graph (per_row x Float32) (shared y Float32) (output (reduce_sum (mul (add x y) x) 1)))",
        &[&[5, 9], &[9]],
        1,
    );
    check(
        "(graph (per_row x Float32) (let* ((a (concat x (mul x 2.0) 1))) (output (slice (transpose a 1 0) 0 2 3))))",
        &[&[5, 4]],
        1,
    );
    check(
        "(graph (per_row x Float32) (let* ((a (exp x))) (output (mul a 2.0) (softmax a))))",
        &[&[4, 9]],
        3,
    );
}
#[test]
fn bias_and_activation() {
    for output in ["s", "(mul s z)", "(mul z z)"] {
        check(
            &format!(
                "(graph (per_row x Float32) (shared w Float32) (shared b Float32)
            (let* ((z (add b (matmul x w))) (s (reciprocal (add 1.0 (exp (mul -1.0 z))))))
            (output {output})))"
            ),
            &[&[17], &[17, 35], &[35]],
            1,
        );
    }
}

#[test]
fn byte_product_broadcast_and_shape_changes() {
    let graph: Graph =
        "(graph (per_row x UInt8) (shared w Float32) (output (matmul (convert x Float32) w)))"
            .parse()
            .unwrap();
    let mut gpu = Device::new().unwrap();
    let x = TensorDescriptor::new(DType::UInt8, [2]);
    let w = TensorDescriptor::new(DType::Float32, [2, 1]);
    let g = graph.resolve(&[x.clone(), w.clone()]).unwrap();
    let cache = Expressions::new(&g, 3);
    assert!(!cache.matches(&g, 1));
    let wider = graph
        .resolve(&[x.clone(), TensorDescriptor::new(DType::Float32, [2, 2])])
        .unwrap();
    assert!(!cache.matches(&wider, 3));
    for constant in [false, true] {
        let bytes = [255u8, 1, 4, 2, 3, 3];
        let inputs = [
            TensorBatch {
                descriptor: x.clone(),
                is_constant: constant,
                rows: 3,
                data: BufferView::from_slice(if constant { &bytes[..2] } else { &bytes }),
            },
            TensorBatch {
                descriptor: w.clone(),
                is_constant: true,
                rows: 3,
                data: BufferView::from_slice(&[1.0f32, 2.0]),
            },
        ];
        let mut result = [0.0f32; 3];
        let mut outputs = [TensorBatchOutput {
            descriptor: g.output_descriptors()[0].clone(),
            data: MutableBufferView::from_slice(&mut result),
            rows: 3,
        }];
        let before = gpu.dispatch_count();
        let mut session = DeviceSession::new(&mut gpu);
        session.set_fusion(&cache);
        session
            .execute(&g, &inputs, &[], &mut outputs, 1 << 20)
            .unwrap();
        drop(session);
        assert_eq!(gpu.dispatch_count() - before, 1);
        assert_eq!(result, if constant { [257.; 3] } else { [257., 8., 9.] });
    }
}

#[test]
fn reuse_tables_only_for_compatible_calls() {
    use tensor_engine_runtime::{Device as _, PlanCache};
    let graph: Graph = "(graph (per_row x Float32) (output (mul x x)))"
        .parse()
        .unwrap();
    let other: Graph = "(graph (per_row x Float32) (output (add x x)))"
        .parse()
        .unwrap();
    let mut gpu = Device::new().unwrap();
    gpu.trace_graph_memory();
    let mut cache = PlanCache::default();
    for (step, (len, budget, resident, hits)) in [
        (8, 4096, false, 0),
        (8, 4096, false, 1),
        (8, 8192, false, 1),
        (16, 8192, false, 1),
        (16, 8192, true, 1),
        (16, 8192, true, 2),
        (16, 8192, true, 2),
    ]
    .into_iter()
    .enumerate()
    {
        let x = step as f32 + 1.;
        let values = vec![x; len];
        let ty = TensorDescriptor::new(DType::Float32, [len]);
        let g = if step == 6 { &other } else { &graph }
            .resolve(std::slice::from_ref(&ty))
            .unwrap();
        let input = TensorBatch {
            descriptor: ty.clone(),
            rows: 1,
            is_constant: false,
            data: BufferView::from_slice(&values),
        };
        let mut data = vec![0f32; len];
        let mut session = DeviceSession::new(&mut gpu);
        session.set_plan_cache(&mut cache);
        if resident {
            let outputs = session
                .execute_resident(&g, &[input], &[None], &[], budget)
                .unwrap();
            drop(session);
            let mut bytes = vec![0u8; len * 4];
            gpu.download(&outputs[0], &mut bytes).unwrap();
            for (v, b) in data.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *v = f32::from_ne_bytes(*b);
            }
        } else {
            let output = TensorBatchOutput {
                descriptor: ty,
                rows: 1,
                data: MutableBufferView::from_slice(&mut data),
            };
            session
                .execute(&g, &[input], &[], &mut [output], budget)
                .unwrap();
            drop(session);
        }
        assert_eq!(data, vec![if step == 6 { x + x } else { x * x }; len]);
        assert_eq!(cache.hits(), hits);
    }
    let (up, down, peak) = gpu.graph_memory();
    assert_eq!((up, down), (352, 352));
    assert!(peak >= 128);
}
