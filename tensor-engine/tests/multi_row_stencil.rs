//! Check independent periodic grids with identical or row-specific halo maps.
#![cfg(all(target_os = "linux", feature = "cuda", not(feature = "rocm")))]
#![allow(clippy::arc_with_non_send_sync)]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_cuda::{Cones, Device, Expressions};
use tensor_engine_ir::Graph;
use tensor_engine_runtime::{Device as Backend, DeviceSession, execute};

fn compare(gpu: &mut Device, rows: usize, height: usize, width: usize, shared: bool, trace: bool) {
    let n = height * width;
    let kind = if shared { "shared" } else { "per_row" };
    let graph: Graph = format!(
        "(graph (per_row x Float32)
         ({kind} w UInt32) ({kind} e UInt32) ({kind} n UInt32) ({kind} s UInt32)
         (output (add (mul x -4.0)
            (add (add (gather x w 0) (gather x e 0))
                 (add (gather x n 0) (gather x s 0))))))"
    )
    .parse()
    .unwrap();
    let types: [_; 5] = std::array::from_fn(|i| {
        TensorDescriptor::new(
            if i == 0 {
                DType::Float32
            } else {
                DType::UInt32
            },
            [n],
        )
    });
    let graph = graph.resolve(&types).unwrap();
    let cones = Cones::new(graph.graph());
    // Dyadic input gives exact Float32 results independent of addition order.
    let old: Vec<f32> = (0..rows * n)
        .map(|i| (((i * 13 + i / 23 + i / n * 197) % 1021) as f32 - 512.) / 64.)
        .collect();
    let maps: [Vec<u32>; 4] = std::array::from_fn(|direction| {
        let grids = if shared { 1 } else { rows };
        (0..grids * n)
            .map(|i| {
                let (r, y, x) = (i / n, i % n / width, i % width);
                let (dx, dy) = (1 + r % 3, 1 + r % 2);
                let offset = match direction {
                    0 => y * width + (x + width - dx) % width,
                    1 => y * width + (x + dx) % width,
                    2 => ((y + height - dy) % height) * width + x,
                    _ => ((y + dy) % height) * width + x,
                };
                offset as u32
            })
            .collect()
    });
    let args: [_; 5] = std::array::from_fn(|i| TensorBatch {
        descriptor: types[i].clone(),
        rows,
        is_constant: shared && i > 0,
        data: if i == 0 {
            BufferView::from_slice(&old)
        } else {
            BufferView::from_slice(&maps[i - 1])
        },
    });
    let mut expected = vec![f32::NAN; old.len()];
    execute(
        &graph,
        &args,
        &mut [TensorBatchOutput {
            descriptor: types[0].clone(),
            rows,
            data: MutableBufferView::from_slice(&mut expected),
        }],
    )
    .unwrap();
    let inputs = args
        .each_ref()
        .map(|a| Some(Arc::new(Backend::upload(gpu, a.data).unwrap())));
    // One invocation per variant in a separate Nsight process.
    for round in 0..if trace { 1 } else { 4 } {
        for fused in [round % 2 == 1, round % 2 == 0] {
            let mut session = DeviceSession::new(gpu);
            session.set_fusion(Expressions::new(&cones).with_stencil(fused));
            session.set_profiling(true);
            let mut times = Vec::new();
            let mut result = None;
            let runs = if trace { 1 } else { 12 };
            let steps = if fused { 1 } else { 5 };
            for i in 0..runs {
                let start = Instant::now();
                let output = session
                    .execute_batch_resident(&graph, &args, &inputs, &[], rows, 1 << 28)
                    .unwrap();
                let ns = start.elapsed().as_nanos();
                if i == 0 {
                    let p = session.profile();
                    assert_eq!(p.len(), steps, "{p:?}");
                    assert!(
                        p.iter().all(|s| s.on_device && s.shared_cpu_rows == 0),
                        "{p:?}"
                    );
                    let name = if fused {
                        "GatherExpression"
                    } else {
                        "Expression"
                    };
                    assert_eq!(p.last().unwrap().fused, Some(name), "{p:?}");
                    session.set_profiling(false);
                }
                if i >= 3 || trace {
                    times.push(ns);
                }
                if i + 1 == runs {
                    result = Some(output);
                }
            }
            let stats = session.resources();
            assert_eq!((stats.uploaded_bytes, stats.downloaded_bytes), (0, 0));
            let peak = stats.peak_bytes;
            drop(session);
            let output = result.unwrap();
            assert_eq!(output.len(), 1);
            for (buffer, reference) in
                [(&output[0], &expected), (inputs[0].as_ref().unwrap(), &old)]
            {
                let mut actual = vec![f32::NAN; reference.len()];
                gpu.download_output(buffer, &mut MutableBufferView::from_slice(&mut actual))
                    .unwrap();
                for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{kind} {rows}x{height}x{width} at {i} fused={fused}"
                    );
                }
            }
            for (sample, ns) in times.into_iter().enumerate() {
                println!(
                    "stencil259,{rows},{height},{width},{kind},{fused},{round},{sample},{ns},{steps},{peak},0"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a physical CUDA GPU"]
fn measure_multi_row_stencils() {
    let mut gpu = Device::new().unwrap();
    let trace = std::env::var_os("TE_STENCIL_TRACE").is_some();
    for (rows, height, width) in [
        (2, 15, 17),
        (3, 16, 16),
        (5, 17, 257),
        (2, 96, 256),
        (4, 96, 256),
        (8, 96, 256),
        (16, 96, 256),
        (4, 15, 17),
        (4, 257, 257),
        (4, 511, 513),
    ] {
        for shared in [true, false] {
            compare(&mut gpu, rows, height, width, shared, trace);
        }
    }
}
