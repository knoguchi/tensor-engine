//! Compare dense materialization with direct consumption of a resident view.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]
#![allow(clippy::arc_with_non_send_sync)]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::{Graph, Node, ResolvedGraph};
use tensor_engine_runtime::{Device, DeviceSession, Fusion, execute};

struct Case {
    op: &'static str,
    layout: &'static str,
    rows: usize,
    m: usize,
    n: usize,
}

fn compare<D: Device, F: Fusion<D>>(
    gpu: &mut D,
    g: &ResolvedGraph<'_>,
    case: &Case,
    make: impl Fn(bool) -> Option<F>,
) {
    let Case {
        op,
        layout,
        rows,
        m,
        n,
    } = *case;
    let ty = g.descriptor(g.graph().inputs()[0]).unwrap();
    let x: Vec<_> = (0..ty.byte_size(rows).unwrap() / 4)
        .map(|i| {
            let j = (i * 17 + i / 23) % 101;
            if op == "prod" {
                if j % 3 == 0 { -1. } else { 1. }
            } else {
                (j as f32 - 50.) / 64.
            }
        })
        .collect();
    let inputs = [TensorBatch {
        descriptor: ty.clone(),
        rows,
        is_constant: false,
        data: BufferView::from_slice(&x),
    }];
    let mut expected: Vec<_> = g
        .output_descriptors()
        .iter()
        .map(|d| vec![f32::NAN; d.byte_size(rows).unwrap() / 4])
        .collect();
    let mut out: Vec<_> = g
        .output_descriptors()
        .iter()
        .zip(&mut expected)
        .map(|(ty, v)| TensorBatchOutput {
            descriptor: ty.clone(),
            rows,
            data: MutableBufferView::from_slice(v),
        })
        .collect();
    execute(g, &inputs, &mut out).unwrap();
    drop(out);
    let input = Arc::new(gpu.upload(BufferView::from_slice(&x)).unwrap());
    let resident = [Some(input.clone())];
    for round in 0..3 {
        for fused in [round % 2 == 1, round % 2 == 0] {
            let mut session = DeviceSession::new(gpu);
            if let Some(f) = make(fused) {
                session.set_fusion(f);
            }
            session.set_profiling(true);
            let mut copies = 0;
            let mut bytes = 0;
            let mut timings = vec![];
            let mut last = None;
            for trial in 0..10 {
                let start = Instant::now();
                let result = session
                    .execute_batch_resident(g, &inputs, &resident, &[], rows, 1 << 28)
                    .unwrap();
                let ns = start.elapsed().as_nanos();
                if trial == 0 {
                    let profile = session.profile();
                    assert!(
                        !profile.is_empty()
                            && profile
                                .iter()
                                .all(|s| s.on_device && s.shared_cpu_rows == 0),
                        "{profile:?}"
                    );
                    let mut reductions = 0;
                    for s in profile {
                        reductions += usize::from(s.fused == Some("StridedReduction"));
                        if matches!(g.node(s.id), Node::Slice { .. } | Node::Transpose { .. })
                            && !g.graph().outputs().contains(&s.id)
                        {
                            copies += 1;
                            bytes += g.descriptor(s.id).unwrap().byte_size(rows).unwrap();
                        }
                    }
                    if fused {
                        assert_eq!(
                            reductions,
                            match layout {
                                "branch" => 2,
                                "visible" => 0,
                                _ => 1,
                            },
                            "{op} {layout} {profile:?}"
                        );
                        if layout != "visible" {
                            assert_eq!(copies, 0);
                        }
                    } else if layout != "visible" {
                        assert!(copies > 0);
                    }
                    session.set_profiling(false);
                }
                if trial >= 3 {
                    timings.push(ns);
                }
                if trial == 9 {
                    last = Some(result);
                }
            }
            let metrics = session.resources();
            assert_eq!((metrics.uploaded_bytes, metrics.downloaded_bytes), (0, 0));
            let peak = metrics.peak_bytes;
            drop(session);
            let mut err = 0.0f32;
            let results = last.unwrap();
            assert_eq!(results.len(), expected.len());
            for (buf, y) in results.iter().zip(&expected) {
                let mut actual = vec![f32::NAN; y.len()];
                gpu.download_output(buf, &mut MutableBufferView::from_slice(&mut actual))
                    .unwrap();
                for (&a, &b) in actual.iter().zip(y) {
                    err = err.max((a - b).abs());
                    assert_eq!(a, b, "{layout} {op} rows={rows} fused={fused}");
                }
            }
            let mut check = vec![0f32; x.len()];
            gpu.download_output(&input, &mut MutableBufferView::from_slice(&mut check))
                .unwrap();
            assert_eq!(check, x);
            let up = x.len() * 4;
            let down = expected.iter().map(|v| v.len() * 4).sum::<usize>();
            for (trial, ns) in timings.into_iter().enumerate() {
                println!(
                    "stride256,{layout},{op},{rows},{m},{n},{fused},{round},{trial},{ns},{copies},{bytes},{up},{down},{peak},{err}"
                );
            }
        }
    }
}

fn suite(mut run: impl FnMut(&ResolvedGraph<'_>, &Case)) {
    for (rows, m, n) in [(1, 7, 13), (3, 33, 65), (8, 128, 257)] {
        for (op, layout) in [
            ("sum", "slice"),
            ("max", "transpose"),
            ("min", "chain"),
            ("prod", "chain"),
            ("sum", "chain"),
            ("sum", "branch"),
            ("max", "visible"),
        ] {
            let case = Case {
                op,
                layout,
                rows,
                m,
                n,
            };
            let view = match layout {
                "slice" => format!("(slice x 1 2 {n})"),
                "transpose" => "(transpose x 1 0)".into(),
                _ => format!("(slice (transpose (slice x 1 2 {n}) 1 0) 1 1 {m})"),
            };
            let other = match layout {
                "branch" => " (reduce_min v 0)",
                "visible" => " v",
                _ => "",
            };
            let graph: Graph = format!(
                "(graph (per_row x Float32) (let* ((v {view})) (output (reduce_{op} v 1){other})))"
            )
            .parse()
            .unwrap();
            let ty = [TensorDescriptor::new(DType::Float32, [m + 2, n + 3])];
            run(&graph.resolve(&ty).unwrap(), &case);
        }
    }
}
#[test]
#[ignore = "requires a physical GPU"]
fn measure_strides() {
    #[cfg(target_os = "macos")]
    {
        let mut gpu = tensor_engine_metal::Device::new().unwrap();
        suite(|g, c| {
            compare(&mut gpu, g, c, |on| {
                on.then(|| tensor_engine_metal::Expressions::new(g, c.rows))
            })
        });
    }
    #[cfg(target_os = "linux")]
    {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        println!("gpu,{}", ctx.name().unwrap());
        if ctx.compute_capability().unwrap() == (6, 1) {
            let mut gpu = tensor_engine_cuda::PascalDevice::new().unwrap();
            suite(|g, c| {
                compare(&mut gpu, g, c, |on| {
                    on.then(tensor_engine_cuda::PascalExpressions::default)
                })
            });
        } else {
            let mut gpu = tensor_engine_cuda::Device::new().unwrap();
            suite(|g, c| {
                let cones = tensor_engine_cuda::Cones::new(g.graph());
                compare(&mut gpu, g, c, |on| {
                    on.then(|| tensor_engine_cuda::Expressions::new(&cones))
                })
            });
        }
    }
}
