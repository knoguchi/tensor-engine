//! Graphs whose operations wait on the GPU, and reuse memory.
#![cfg(target_os = "macos")]

use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorBatchOutput, TensorDescriptor,
};
use tensor_engine_ir::Graph;
use tensor_engine_metal::Device;
use tensor_engine_runtime::{DeviceSession, execute};

/// Computes the outputs of `[size, size]` matrices x and y on both devices.
fn check(session: &mut DeviceSession<'_, Device>, outputs: &[String], size: usize, seed: usize) {
    let outputs = outputs.join(" ");
    let graph = format!("(graph (per_row x Float32) (per_row y Float32) (output {outputs}))");
    let graph: Graph = graph.parse().unwrap();
    let data: [Vec<f32>; 2] = std::array::from_fn(|i| {
        (0..size * size)
            .map(|j| ((j * 7919 + seed + i) % 1009) as f32 / 1009. / size as f32)
            .collect()
    });
    let descriptor = TensorDescriptor::new(DType::Float32, [size, size]);
    let inputs = [0, 1].map(|i| TensorBatch {
        descriptor: descriptor.clone(),
        data: BufferView::from_slice(&data[i]),
        rows: 1,
        is_constant: false,
    });
    let resolved = graph
        .resolve(&[descriptor.clone(), descriptor.clone()])
        .unwrap();
    let count = resolved.output_descriptors().len();
    let mut results = [0, 1].map(|_| vec![vec![0f32; size * size]; count]);
    for (device, results) in results.iter_mut().enumerate() {
        let mut outputs: Vec<_> = results
            .iter_mut()
            .map(|data| TensorBatchOutput {
                descriptor: descriptor.clone(),
                data: MutableBufferView::from_slice(data),
                rows: 1,
            })
            .collect();
        if device == 0 {
            execute(&resolved, &inputs, &mut outputs).unwrap();
        } else {
            session
                .execute(&resolved, &inputs, &[], &mut outputs, 1 << 30)
                .unwrap();
        }
    }
    let [expected, actual] = &results;
    for (expected, actual) in expected.iter().zip(actual) {
        let largest = expected.iter().fold(0f32, |a, &b| a.max(b.abs()));
        for (i, (x, y)) in expected.iter().zip(actual).enumerate() {
            let is_close = (x - y).abs() <= 1e-4 * largest;
            assert!(is_close, "size {size}, seed {seed} at {i}: {x} {y}");
        }
    }
}

#[test]
fn queued_operations_match_the_cpu() {
    let mut device = Device::new().unwrap();
    let mut session = DeviceSession::new(&mut device);
    // Many operations that depend on each other, of both kinds of kernels.
    let mut chain = "x".to_string();
    for _ in 0..12 {
        chain = format!("(sqrt (add (matmul {chain} y) (mul (exp x) y)))");
    }
    let outputs = [
        chain.clone(),
        "(exp x)".to_string(),
        format!("(mul (exp x) {chain})"),
    ];
    for seed in 0..20 {
        // The sizes change, so that memory of other sizes is free.
        for size in [16, 17, 64, 70] {
            check(&mut session, &outputs[seed % 3..], size, seed);
        }
    }
}

#[test]
#[allow(
    clippy::arc_with_non_send_sync,
    reason = "DeviceSession shares Metal graph buffers through Arc even in a single-threaded session"
)]
fn independent_readbacks_survive_source_release_and_early_exit() {
    use std::sync::Arc;
    use tensor_engine_runtime::Device as _;
    let mut device = Device::new().unwrap();
    device.trace_graph_memory();
    let original = [7u8; 128];
    let source = Arc::new(
        tensor_engine_runtime::Device::upload(&mut device, BufferView::from_slice(&original))
            .unwrap(),
    );
    let mut first = [0u8; 128];
    let mut second = [0u8; 128];
    let mut short = [0u8; 127];
    // SAFETY: the upload is complete and unchanged. Each destination
    // outlives its fence, including on unwinding.
    let (a, b) = unsafe {
        assert!(source.read_async(&mut short).is_err());
        (
            source.read_async(&mut first).unwrap(),
            source.read_async(&mut second).unwrap(),
        )
    };
    drop(source);
    drop(a);
    assert_eq!(first, original);
    assert_eq!(device.graph_memory().1, 128);
    // Recycle other buffers while the second copy remains outstanding.
    let mut session = DeviceSession::new(&mut device);
    check(&mut session, &["(mul x y)".to_string()], 16, 5);
    drop(session);
    let downloaded = device.graph_memory().1;
    assert_eq!(downloaded, 256 + 16 * 16 * 4);
    b.wait();
    assert_eq!(second, original);
    assert_eq!(device.graph_memory().1, downloaded);
    assert!(
        device
            .prefetch_input(BufferView::from_slice(&original), 127)
            .unwrap()
            .is_none()
    );
}

#[test]
fn lookahead_respects_staging_limit_and_uses_new_inputs() {
    let mut device = Device::new().unwrap();
    let graph: Graph = "(graph (per_row x Float32) (per_row y Float32) (output (add (mul x x) y)))"
        .parse()
        .unwrap();
    let ty = TensorDescriptor::new(DType::Float32, [32]);
    let g = graph.resolve(&[ty.clone(), ty.clone()]).unwrap();
    let mut session = DeviceSession::new(&mut device);
    for (limit, budget, y, expected) in [
        (127, 4096, 3., 0),
        (128, 4096, 7., 128),
        (128, 512, 8., 128),
    ] {
        session.set_input_prefetch_limit(limit);
        let data = [[2f32; 32], [y; 32]];
        let inputs = data.each_ref().map(|x| TensorBatch {
            descriptor: ty.clone(),
            data: BufferView::from_slice(x),
            rows: 1,
            is_constant: false,
        });
        let mut out = [0f32; 32];
        let output = TensorBatchOutput {
            descriptor: ty.clone(),
            data: MutableBufferView::from_slice(&mut out),
            rows: 1,
        };
        session
            .execute(&g, &inputs, &[], &mut [output], budget)
            .unwrap();
        assert_eq!(out, [4. + y; 32]);
        assert_eq!(session.resources().prefetched_input_bytes, expected);
        assert!(session.resources().peak_bytes <= budget);
    }
}

#[test]
fn resident_chain_reports_bad_index_once_and_replays_with_fresh_inputs() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut pipeline = ResidentPipeline::new(Device::new().unwrap(), 4096, EvictionPolicy::Lru, 2);
    let gather = "(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))";
    let add = "(graph (per_row x Float32) (output (add x x)))";
    for index in [42u32, 1, 0] {
        let arg = |dtype, n, data| TensorBatch {
            descriptor: TensorDescriptor::new(dtype, [n]),
            data,
            rows: 1,
            is_constant: false,
        };
        let ids = [index];
        let inputs = [
            arg(DType::Float32, 2, BufferView::from_slice(&[2f32, 3.])),
            arg(DType::UInt32, 1, BufferView::from_slice(&ids)),
        ];
        let mut x = pipeline
            .submit(
                1,
                gather.parse().unwrap(),
                &inputs,
                &[None, None],
                &[],
                1,
                4096,
            )
            .unwrap()
            .buffers
            .remove(0);
        for _ in 0..12 {
            let empty = arg(DType::Float32, 1, BufferView::from_bytes(&[]));
            x = pipeline
                .submit(2, add.parse().unwrap(), &[empty], &[Some(x)], &[], 1, 4096)
                .unwrap()
                .buffers
                .remove(0);
        }
        let mut out = [0f32];
        let read = pipeline.download_output(&x, &mut MutableBufferView::from_slice(&mut out));
        if index == 42 {
            assert_eq!(
                read.unwrap_err().code(),
                tensor_engine_core::ErrorCode::IndexOutOfRange
            );
        } else {
            read.unwrap();
            assert_eq!(out[0], (2. + index as f32) * 4096.);
        }
    }
    assert_eq!(pipeline.plan_hits(), 37);
}
