//! Same resident slice workload on Apple silicon and NVIDIA hardware.
#![cfg(any(target_os = "macos", all(target_os = "linux", feature = "cuda")))]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor,
    memory::{self, Space},
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
use tensor_engine_ir::Graph;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{Device, DeviceSession};

const BUDGET: usize = 256 << 20;
type Buffer = <Gpu as Device>::Buffer;

fn input(shape: &[usize], rows: usize) -> TensorBatch<'static> {
    TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, shape),
        data: BufferView::from_slice(&[] as &[f32]),
        rows,
        is_constant: false,
    }
}
#[allow(clippy::arc_with_non_send_sync)]
fn upload(gpu: &mut Gpu, x: &[f32]) -> Arc<Buffer> {
    Arc::new(Device::upload(gpu, BufferView::from_slice(x)).unwrap())
}
fn check(gpu: &mut Gpu, y: &Buffer, expected: &[f32]) {
    let mut dst = vec![0.; expected.len()];
    gpu.download_output(y, &mut MutableBufferView::from_slice(&mut dst))
        .unwrap();
    assert!(dst == expected);
}

#[test]
#[ignore = "resident slice benchmark on real hardware"]
fn measure_slices() {
    let mut gpu = Gpu::new().unwrap();
    for (rows, h, w, axis, start, len) in [
        (1, 64, 64, 0, 0, 1),
        (1, 257, 129, 0, 17, 63),
        (1, 1024, 1024, 0, 512, 256),
        (1, 4096, 4096, 0, 0, 1),
        (1, 4096, 4096, 0, 2033, 32),
        (1, 4096, 4096, 0, 2048, 2048),
        (1, 1024, 1024, 1, 5, 31),
        (8, 128, 256, 0, 1, 64),
        (1, 1024, 1024, 0, 0, 1024),
    ] {
        let x: Vec<f32> = (0..rows * h * w).map(|i| (i % 65521) as f32).collect();
        let expected: Vec<_> = x
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                let at = if axis == 0 { i / w % h } else { i % w };
                (start..start + len).contains(&at).then_some(v)
            })
            .collect();
        let args = [input(&[h, w], rows)];
        let graph: Graph =
            format!("(graph (per_row x Float32) (output (slice x {axis} {start} {len})))")
                .parse()
                .unwrap();
        let resolved = graph.resolve(&[args[0].descriptor.clone()]).unwrap();
        let device = [Some(upload(&mut gpu, &x))];
        let _input = memory::hold(Space::Device, x.len() * 4);
        let mut session = DeviceSession::new(&mut gpu);
        let mut times = vec![];
        for trial in 0..24 {
            memory::reset_peaks();
            let begin = Instant::now();
            let out = session
                .execute_batch_resident(&resolved, &args, &device, &[], rows, BUDGET)
                .unwrap();
            let ns = begin.elapsed().as_nanos();
            if trial >= 3 {
                times.push(ns);
            }
            if trial == 23 {
                let stats = session.resources();
                let host = memory::peak(Space::Host);
                let peak = memory::peak(Space::Device);
                drop(session);
                check(&mut gpu, &out[0], &expected);
                println!(
                    "slice,{rows},{h},{w},{axis},{start},{len},{},{},{host},{peak},{}",
                    stats.uploaded_bytes,
                    stats.downloaded_bytes,
                    times
                        .iter()
                        .map(u128::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                );
                break;
            }
        }
    }
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn nested_and_sibling_outputs_survive_the_producer() {
    use tensor_engine_runtime::{EvictionPolicy, ResidentPipeline};
    let mut pipe = ResidentPipeline::new(Gpu::new().unwrap(), BUDGET, EvictionPolicy::Lru, 2);
    let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let producer = "(graph (per_row x Float32)
        (let* ((a (add x x))) (output (slice a 0 1 6) (slice a 0 2 4))))";
    let first = pipe
        .submit(
            1,
            producer.parse().unwrap(),
            &[TensorBatch {
                data: BufferView::from_slice(&x),
                ..input(&[8], 1)
            }],
            &[None],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    assert_eq!(first.resources.downloaded_bytes, 0);
    assert_eq!(first.resources.uploaded_bytes, 32);
    let nested = pipe
        .submit(
            2,
            "(graph (per_row y Float32) (output (slice y 0 1 4)))"
                .parse()
                .unwrap(),
            &[input(&[6], 1)],
            &[Some(first.buffers[0].clone())],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    assert_eq!(
        nested.resources.downloaded_bytes + nested.resources.uploaded_bytes,
        0
    );
    let sibling = first.buffers[1].clone();
    drop(first);
    let result = pipe
        .submit(
            3,
            "(graph (per_row a Float32) (per_row b Float32) (output (add a b)))"
                .parse()
                .unwrap(),
            &[input(&[4], 1), input(&[4], 1)],
            &[Some(nested.buffers[0].clone()), Some(sibling)],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    assert_eq!(
        result.resources.downloaded_bytes + result.resources.uploaded_bytes,
        0
    );
    let mut dst = [0f32; 4];
    pipe.download_output(
        &result.buffers[0],
        &mut MutableBufferView::from_slice(&mut dst),
    )
    .unwrap();
    assert_eq!(dst, [8., 12., 16., 20.]);
    pipe.download_output(
        &nested.buffers[0],
        &mut MutableBufferView::from_slice(&mut dst),
    )
    .unwrap();
    assert_eq!(dst, [4., 6., 8., 10.]);
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn resident_offset_reaches_matrix_product() {
    let mut gpu = Gpu::new().unwrap();
    let x: Vec<f32> = (0..65 * 64).map(|v| v as f32).collect();
    let identity: Vec<f32> = (0..64 * 64)
        .map(|i| if i % 65 == 0 { 1. } else { 0. })
        .collect();
    let a = upload(&mut gpu, &x);
    let owner = Arc::downgrade(&a);
    let b = upload(&mut gpu, &identity);
    let mut s = DeviceSession::new(&mut gpu);
    let slice: Graph = "(graph (per_row x Float32) (output (slice x 0 1 64)))"
        .parse()
        .unwrap();
    let arg = input(&[65, 64], 1);
    let graph = slice
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let mut out = s
        .execute_batch_resident(&graph, &[arg], &[Some(a)], &[], 1, BUDGET)
        .unwrap();
    assert_eq!(
        s.resources().downloaded_bytes + s.resources().uploaded_bytes,
        0
    );
    assert!(owner.upgrade().is_some(), "slice must retain its source");
    let product: Graph = "(graph (per_row a Float32) (per_row b Float32) (output (matmul a b)))"
        .parse()
        .unwrap();
    let args = [input(&[64, 64], 1), input(&[64, 64], 1)];
    let g = product
        .resolve(&args.each_ref().map(|x| x.descriptor.clone()))
        .unwrap();
    let result = s
        .execute_batch_resident(&g, &args, &[out.pop(), Some(b)], &[], 1, BUDGET)
        .unwrap();
    assert_eq!(
        s.resources().downloaded_bytes + s.resources().uploaded_bytes,
        0
    );
    drop(s);
    assert!(
        owner.upgrade().is_none(),
        "last view must release its source"
    );
    check(&mut gpu, &result[0], &x[64..]);
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
#[allow(clippy::arc_with_non_send_sync)]
fn unaligned_bytes_stay_on_device() {
    let mut gpu = Gpu::new().unwrap();
    let a =
        Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&[7u8, 8, 9, 10, 11])).unwrap());
    let mut s = DeviceSession::new(&mut gpu);
    let slice: Graph = "(graph (per_row x UInt8) (output (slice x 0 1 3)))"
        .parse()
        .unwrap();
    let arg = TensorBatch {
        descriptor: TensorDescriptor::new(DType::UInt8, [5]),
        ..input(&[5], 1)
    };
    let graph = slice
        .resolve(std::slice::from_ref(&arg.descriptor))
        .unwrap();
    let out = s
        .execute_batch_resident(&graph, &[arg], &[Some(a)], &[], 1, BUDGET)
        .unwrap();
    assert_eq!(
        s.resources().downloaded_bytes + s.resources().uploaded_bytes,
        0
    );
    drop(s);
    let mut dst = [0u8; 3];
    gpu.download_output(&out[0], &mut MutableBufferView::from_slice(&mut dst))
        .unwrap();
    assert_eq!(dst, [8, 9, 10]);
}
