//! Resident view consumers. Compare the same resolved graph with and without
//! expression selection, then check every output against the CPU interpreter.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::{Cardinality, Graph, Node};
#[cfg(target_os = "macos")]
use tensor_engine_metal::{Device, Expressions};
use tensor_engine_runtime::{Device as _, DeviceSession, execute};

const BUDGET: usize = 1 << 28;
const WARM: usize = 3;
const TRIALS: usize = 11;

fn compare(gpu: &mut Device, rows: usize, m: usize, n: usize, case: &str) {
    let sliced = format!("(slice x 2 2 {n})");
    let rotated = format!("(transpose {sliced} 1 0 2)");
    let (body, rhs) = match case {
        "permute" => ("(output (abs (transpose x 2 0 1)))".into(), None),
        "slice" => (format!("(output (add {sliced} y))"), Some(vec![n])),
        "chain" => (format!("(output (add {rotated} y))"), Some(vec![n])),
        "singleton" => (format!("(output (add {sliced} (slice x 2 1 1)))"), None),
        "both" => (
            format!("(output (mul {rotated} (slice (transpose y 1 0) 1 1 {n})))"),
            Some(vec![n + 3, 3]),
        ),
        // A visible view must still have dense storage, even though its
        // arithmetic consumer is allowed to read directly from x.
        "mixed" => (
            format!("(let* ((v {rotated})) (output (abs v) (reduce_sum v 1)))"),
            None,
        ),
        "exposed" => (format!("(let* ((v {rotated})) (output (abs v) v))"), None),
        _ => unreachable!(),
    };
    let mut types = vec![TensorDescriptor::new(DType::Float32, vec![3, m, n + 3])];
    let shared = if let Some(shape) = rhs {
        types.push(TensorDescriptor::new(DType::Float32, shape));
        "(shared y Float32)"
    } else {
        ""
    };
    let graph: Graph = format!("(graph (per_row x Float32) {shared} {body})")
        .parse()
        .unwrap();
    let resolved = graph.resolve(&types).unwrap();
    let data: Vec<Vec<f32>> = types
        .iter()
        .enumerate()
        .map(|(i, ty)| {
            let bytes = ty.byte_size(if i == 0 { rows } else { 1 }).unwrap();
            (0..bytes / 4)
                .map(|j| ((j * 7919 + i * 37) % 65521) as f32 / 32768. - 1.)
                .collect()
        })
        .collect();
    let inputs: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, ty)| TensorBatch {
            descriptor: ty.clone(),
            rows,
            is_constant: i != 0,
            data: BufferView::from_slice(&data[i]),
        })
        .collect();
    let descriptors = resolved.output_descriptors();
    let mut reference: Vec<_> = descriptors
        .iter()
        .map(|ty| vec![f32::NAN; ty.byte_size(rows).unwrap() / 4])
        .collect();
    let mut outputs: Vec<_> = descriptors
        .iter()
        .zip(&mut reference)
        .map(|(ty, v)| TensorBatchOutput {
            descriptor: ty.clone(),
            rows,
            data: MutableBufferView::from_slice(v),
        })
        .collect();
    execute(&resolved, &inputs, &mut outputs).unwrap();
    drop(outputs);

    #[allow(clippy::arc_with_non_send_sync)]
    let resident: Vec<_> = data
        .iter()
        .map(|v| {
            Some(Arc::new(
                tensor_engine_runtime::Device::upload(gpu, BufferView::from_slice(v)).unwrap(),
            ))
        })
        .collect();
    let measure = matches!(case, "permute" | "slice" | "chain");
    #[cfg(target_os = "linux")]
    let cones = Cones::new(&graph);
    // Alternate the order so that neither path always warms the GPU first.
    let mut samples = [Vec::new(), Vec::new()];
    let rounds = if measure { 5 } else { 1 };
    for round in 0..rounds {
        for fuse in [round % 2 == 1, round % 2 == 0] {
            let mut session = DeviceSession::new(gpu);
            if fuse {
                #[cfg(target_os = "linux")]
                session.set_fusion(Expressions::new(&cones));
                #[cfg(target_os = "macos")]
                session.set_fusion(Expressions::new(&resolved, rows));
            }
            session.set_profiling(true);
            let times = &mut samples[usize::from(fuse)];
            let mut last = None;
            let mut launches = 0;
            let mut view_bytes = 0;
            let count = if measure { 1 + WARM + TRIALS } else { 1 };
            for run in 0..count {
                let start = Instant::now();
                let result = session
                    .execute_batch_resident(&resolved, &inputs, &resident, &[], rows, BUDGET)
                    .unwrap();
                let elapsed = start.elapsed().as_nanos();
                if run > WARM {
                    times.push(elapsed);
                }
                let r = session.resources();
                assert_eq!((r.uploaded_bytes, r.downloaded_bytes), (0, 0));
                if run == 0 {
                    let profile = session.profile();
                    assert!(
                        !profile.is_empty()
                            && profile
                                .iter()
                                .all(|p| p.on_device && p.shared_cpu_rows == 0),
                        "{case} {profile:?}"
                    );
                    // Each map in these fixtures is one dispatch. Count the
                    // bytes written to materialize views, excluding read traffic.
                    launches = profile.len();
                    for step in profile {
                        if matches!(
                            graph.node(step.id),
                            Node::Transpose { .. } | Node::Slice { .. }
                        ) {
                            let stored = if graph.cardinality(step.id) == Cardinality::Shared {
                                1
                            } else {
                                rows
                            };
                            view_bytes += resolved
                                .descriptor(step.id)
                                .unwrap()
                                .byte_size(stored)
                                .unwrap();
                        }
                    }
                    if fuse {
                        assert_eq!(
                            profile
                                .iter()
                                .filter(|p| p.fused == Some("StridedView"))
                                .count(),
                            1,
                            "{case} {profile:?}"
                        );
                    }
                    if fuse && case == "mixed" {
                        assert_eq!(launches, 2);
                        assert!(profile.iter().any(|p| p.fused == Some("StridedReduction")));
                        assert_eq!(view_bytes, 0);
                    } else if fuse && case != "exposed" {
                        assert_eq!(launches, 1, "{case} {profile:?}");
                        assert_eq!(profile[0].fused, Some("StridedView"), "{case}");
                        assert_eq!(view_bytes, 0);
                    } else {
                        assert!(view_bytes > 0, "{case} {profile:?}");
                    }
                    session.set_profiling(false);
                }
                if run + 1 == count {
                    last = Some(result);
                }
            }
            let peak = session.resources().peak_bytes;
            drop(session);
            let result = last.unwrap();
            assert_eq!(result.len(), reference.len());
            for (out, expected) in result.iter().zip(&reference) {
                let mut actual = vec![f32::NAN; expected.len()];
                gpu.download_output(out, &mut MutableBufferView::from_slice(&mut actual))
                    .unwrap();
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    if case == "mixed" {
                        assert!((a - b).abs() < 1e-5);
                    } else {
                        assert_eq!(a, b, "{case}, rows={rows}, fused={fuse}, index={i}");
                    }
                }
            }
            if measure && round + 1 == rounds {
                times.sort_unstable();
                let mode = if fuse { "strided" } else { "materialized" };
                println!(
                    "view,{case},{rows},{m},{n},{mode},{},{launches},{view_bytes},{peak},0",
                    times[times.len() / 2]
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA or Metal"]
fn shared_operand_and_visible_intermediate() {
    let gpu = &mut Device::new().unwrap();
    for case in ["both", "exposed", "singleton", "mixed"] {
        compare(gpu, 3, 7, 13, case);
    }
}

#[test]
#[ignore = "resident CUDA or Metal benchmark"]
fn measure() {
    let gpu = &mut Device::new().unwrap();
    println!(
        "kind,case,rows,m,n,mode,median_ns,dispatches,view_write_bytes,peak_bytes,max_cpu_error"
    );
    for rows in [1, 8, 64] {
        for (m, n) in [(17, 35), (128, 256)] {
            for case in ["permute", "slice", "chain"] {
                compare(gpu, rows, m, n, case);
            }
        }
    }
}
