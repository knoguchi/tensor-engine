//! A/B/A/B on the same graph ID. Time submission through completion only.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::{Device as Gpu, GraphBuffer};
use tensor_engine_ir::{BinaryOp, Cardinality, Graph, GraphBuilder, ShapeConstraint, TensorType};
#[cfg(target_os = "macos")]
use tensor_engine_metal::{Device as Gpu, GraphBuffer};
use tensor_engine_runtime::{Device, EvictionPolicy, ResidentPipeline};

const T: usize = 32;
const K: [usize; 2] = [64, 256];
const LIMIT: usize = 64 << 20;
const TIGHT: usize = 16 << 10;

fn graph(reverse: bool) -> Graph {
    let mut b = GraphBuilder::new();
    let ty = TensorType::new(DType::Float32, ShapeConstraint::Unknown);
    let x = b.input(ty.clone(), Cardinality::PerRow);
    let w = b.input(ty, Cardinality::Shared);
    let mut rows = Vec::new();
    for i in 0..T {
        let row = b
            .slice(x, 0, if reverse { T - 1 - i } else { i }, 1)
            .unwrap();
        let first = b.matmul(row, w).unwrap();
        rows.push(b.matmul(first, w).unwrap());
    }
    let matrix = b.concat_many(&rows, 0).unwrap();
    let out = b.binary(BinaryOp::Add, matrix, x).unwrap();
    b.finish([out]).unwrap()
}

struct Case {
    args: [TensorBatch<'static>; 2],
    buffers: [Option<Arc<GraphBuffer>>; 2],
    expected: Vec<f32>,
    ns: Vec<u128>,
    peak: usize,
    error: f32,
}

#[allow(clippy::arc_with_non_send_sync)]
fn case(gpu: &mut Gpu, k: usize, reverse: bool) -> Case {
    // Dyadic inputs let a scalar reference check both projection stages
    // and row order without depending on the baseline GPU implementation.
    let x: Vec<_> = (0..T * k)
        .map(|i| (((i * 193 % 10007) % 31) as f32 - 15.) / 16.)
        .collect();
    let w: Vec<_> = (0..k * k)
        .map(|i| (((i * 7919 % 1009) % 7) as f32 - 3.) / 32.)
        .collect();
    let project = |a: &[f32]| -> Vec<f32> {
        let mut y = vec![0.; T * k];
        for (row, out) in a.chunks_exact(k).zip(y.chunks_exact_mut(k)) {
            for (&v, weight) in row.iter().zip(w.chunks_exact(k)) {
                for (dst, &u) in out.iter_mut().zip(weight) {
                    *dst += v * u;
                }
            }
        }
        y
    };
    let projected = project(&project(&x));
    let mut expected = x.clone();
    for (i, row) in expected.chunks_exact_mut(k).enumerate() {
        let start = if reverse { T - 1 - i } else { i };
        for (a, b) in row.iter_mut().zip(&projected[start * k..]) {
            *a += b;
        }
    }
    let args = [(T, false), (k, true)].map(|(rows, is_constant)| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [rows, k]),
        rows: 1,
        is_constant,
        data: BufferView::from_slice(&[] as &[u8]),
    });
    let buffers = [x, w].map(|v| {
        Some(Arc::new(
            Device::upload(gpu, BufferView::from_slice(&v)).unwrap(),
        ))
    });
    Case {
        args,
        buffers,
        expected,
        ns: vec![],
        peak: 0,
        error: 0.,
    }
}

#[test]
#[ignore = "requires Metal or CUDA"]
fn alternating_projection_stages() {
    for reverse in [false, true] {
        let mut runs = [0, LIMIT, TIGHT].map(|budget| {
            let mut gpu = Gpu::new().unwrap();
            let cases = K.map(|k| case(&mut gpu, k, reverse));
            let mut pipe = ResidentPipeline::new(gpu, LIMIT, EvictionPolicy::Lru, 4).with_fusion();
            if budget != 0 {
                pipe = pipe.with_batch_stages();
                pipe.set_batch_workspace(budget);
            }
            (budget, pipe, cases)
        });
        // Rotate modes across pairs. Each pipeline sees both shapes in order.
        for round in 0..13 {
            for j in 0..3 {
                let (budget, pipe, cases) = &mut runs[(j + round) % 3];
                for (k, case) in K.into_iter().zip(cases) {
                    let g = graph(reverse);
                    let start = Instant::now();
                    let out = pipe
                        .submit(1, g, &case.args, &case.buffers, &[], 1, LIMIT)
                        .unwrap();
                    pipe.finish().unwrap();
                    if round >= 2 {
                        case.ns.push(start.elapsed().as_nanos());
                    }
                    let r = out.resources;
                    assert_eq!((r.uploaded_bytes, r.downloaded_bytes), (0, 0));
                    case.peak = case.peak.max(r.peak_bytes);
                    assert_eq!(out.descriptors, [case.args[0].descriptor.clone()]);
                    let mut actual = vec![f32::NAN; T * k];
                    pipe.download_output(
                        &out.buffers[0],
                        &mut MutableBufferView::from_slice(&mut actual),
                    )
                    .unwrap();
                    for (&a, &b) in actual.iter().zip(&case.expected) {
                        let err = (a - b).abs();
                        assert!(
                            err < 1e-4,
                            "k={k} reverse={reverse} budget={budget}, {a} vs {b}"
                        );
                        case.error = case.error.max(err);
                    }
                    if round == 12 {
                        let s = pipe.batch_stats();
                        case.ns.sort_unstable();
                        let median = case.ns[case.ns.len() / 2];
                        println!(
                            "batches,{reverse},{k},{budget},{median},{},{},{},{},{},{},{},{},{}",
                            case.peak,
                            case.error,
                            s.hits,
                            s.builds,
                            s.width,
                            s.packed_bytes,
                            s.products_saved,
                            s.matrix_reuses,
                            s.peak_bytes
                        );
                        if *budget != 0 {
                            assert!(s.hits >= 22 && s.builds == 2);
                            assert!(s.width > 1 && s.products_saved > 0 && s.matrix_reuses > 0);
                            assert_eq!(s.packed_bytes > 0, reverse);
                            if *budget == TIGHT && k == 256 {
                                assert!(s.width < T);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Metal or CUDA"]
fn device_budget_and_lru() {
    let mut gpu = Gpu::new().unwrap();
    let c = case(&mut gpu, 256, false);
    let mut pipe = ResidentPipeline::new(gpu, LIMIT, EvictionPolicy::Lru, 2)
        .with_fusion()
        .with_batch_stages();
    for (budget, scratch) in [
        (LIMIT, LIMIT),
        (LIMIT - 1, LIMIT),
        (336 << 10, LIMIT),
        (LIMIT, LIMIT),
        (LIMIT, 0),
        (336 << 10, LIMIT),
    ] {
        pipe.set_budget(budget);
        pipe.set_batch_workspace(scratch);
        let out = pipe
            .submit(1, graph(false), &c.args, &c.buffers, &[], 1, budget)
            .unwrap();
        pipe.finish().unwrap();
        let s = pipe.batch_stats();
        println!(
            "budget,{budget},{scratch},{},{},{},{},{},{}",
            s.width,
            s.peak_bytes,
            out.resources.peak_bytes,
            s.hits,
            s.builds,
            out.resources.downloaded_bytes
        );
        assert!(out.resources.peak_bytes <= budget);
        assert_eq!(
            (out.resources.uploaded_bytes, out.resources.downloaded_bytes),
            (0, 0)
        );
        if scratch == 0 {
            assert_eq!(s.width, 1);
        } else if budget >= LIMIT - 1 {
            assert_eq!(s.width, T);
        } else {
            assert!((2..T).contains(&s.width));
        }
        let mut actual = vec![0f32; T * 256];
        pipe.download_output(
            &out.buffers[0],
            &mut MutableBufferView::from_slice(&mut actual),
        )
        .unwrap();
        assert_eq!(actual, c.expected);
    }
    assert_eq!((pipe.batch_stats().hits, pipe.batch_stats().builds), (2, 4));
}
