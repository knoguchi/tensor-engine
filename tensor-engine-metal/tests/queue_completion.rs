//! Completion boundaries for a chain of small dispatches on one queue.
#![cfg(target_os = "macos")]

use std::time::Instant;
use tensor_engine_core::{BufferView, DType, TensorDescriptor};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{Device as _, DeviceOp, Operand};

fn chain(repeats: usize, check_prefix: bool) {
    let mut gpu = Device::new().unwrap();
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32) (output (add x y)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [64]);
    let g = graph.resolve(&[ty.clone(), ty.clone()]).unwrap();
    let id = graph.outputs()[0];
    let operands = [0, 1].map(|_| Operand {
        descriptor: &ty,
        offset: 0,
        is_constant: false,
        is_converted: false,
    });
    let op = DeviceOp {
        id,
        node: g.node(id),
        operands: &operands,
        output: &ty,
        rows: 1,
    };
    let one = tensor_engine_runtime::Device::upload(&mut gpu, BufferView::from_slice(&[1f32; 64]))
        .unwrap();
    for count in [8, 65, 257] {
        let mut waits = Vec::new();
        let mut elapsed = Vec::new();
        for _ in 0..repeats {
            let start = Instant::now();
            let mut data = gpu.enqueue(&op, &[&one, &one]).unwrap();
            for _ in 1..count {
                data = gpu.enqueue(&op, &[&data, &one]).unwrap();
            }
            let submitted = Instant::now();
            if check_prefix {
                gpu.wait_prefix().unwrap();
                data = gpu.enqueue(&op, &[&data, &one]).unwrap();
            }
            gpu.finish().unwrap();
            waits.push(submitted.elapsed().as_nanos());
            elapsed.push(start.elapsed().as_nanos());
            let mut dst = [0u8; 256];
            gpu.download(&data, &mut dst).unwrap();
            for &word in dst.as_chunks::<4>().0 {
                assert_eq!(
                    f32::from_ne_bytes(word),
                    (count + 1 + usize::from(check_prefix)) as f32
                );
            }
            tensor_engine_metal::flush_timeline();
        }
        waits.sort_unstable();
        elapsed.sort_unstable();
        println!(
            "operations={count} median_finish_ns={} median_total_ns={}",
            waits[repeats / 2],
            elapsed[repeats / 2]
        );
    }
}

#[test]
fn prefix_completion_preserves_open_encoder() {
    chain(2, true);
}

#[test]
#[ignore = "Metal completion microbenchmark"]
fn completion_latency() {
    chain(101, false);
}
