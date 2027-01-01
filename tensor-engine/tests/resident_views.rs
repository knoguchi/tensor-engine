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
use tensor_engine_runtime::{
    Device, DeviceSession, EvictionPolicy, ModelRequest, ResidentPipeline, SliceUpdate,
};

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

fn pipeline(gpu: Gpu) -> ResidentPipeline<Gpu> {
    ResidentPipeline::new(gpu, BUDGET, EvictionPolicy::Lru, 4)
}
fn read(pipe: &mut ResidentPipeline<Gpu>, b: &Buffer, n: usize) -> Vec<f32> {
    let mut dst = vec![0f32; n];
    pipe.download_output(b, &mut MutableBufferView::from_slice(&mut dst))
        .unwrap();
    dst
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
fn preserve_views_and_retry_updates() {
    let mut gpu = Gpu::new().unwrap();
    let mut x = upload(&mut gpu, &[0., 1., 2., 3., 4., 5., 6., 7.]);
    let patch = upload(&mut gpu, &[81., 82.]);
    let mut pipe = pipeline(gpu);
    let mut views = pipe
        .submit(
            1,
            "(graph (per_row x Float32) (output (slice x 0 2 4)))"
                .parse()
                .unwrap(),
            &[input(&[8], 1)],
            &[Some(x.clone())],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    let mut v = views.buffers.pop().unwrap();
    let plan = |size, start| {
        SliceUpdate::new(
            &input(&[size], 1).descriptor,
            &input(&[2], 1).descriptor,
            1,
            0,
            start,
        )
        .unwrap()
    };
    pipe.set_budget(31);
    assert_eq!(
        pipe.update_slice(&mut x, &patch, plan(8, 3))
            .unwrap_err()
            .code(),
        tensor_engine_core::ErrorCode::ResourceExhausted
    );
    assert_eq!(read(&mut pipe, &x, 8), [0., 1., 2., 3., 4., 5., 6., 7.]);
    pipe.set_budget(32);
    assert_eq!(
        pipe.update_slice(&mut x, &patch, plan(8, 3))
            .unwrap()
            .peak_bytes,
        32
    );
    assert_eq!(read(&mut pipe, &x, 8), [0., 1., 2., 81., 82., 5., 6., 7.]);
    assert_eq!(read(&mut pipe, &v, 4), [2., 3., 4., 5.]);
    // A view is read-only even when it has the last handle to its owner.
    assert_eq!(
        pipe.update_slice(&mut v, &patch, plan(4, 0))
            .unwrap()
            .peak_bytes,
        16
    );
    assert_eq!(read(&mut pipe, &v, 4), [81., 82., 4., 5.]);
    let request = ModelRequest::default();
    assert!(request.cancel());
    assert_eq!(
        pipe.update_slice_cancellable(&mut x, &patch, plan(8, 6), &request)
            .unwrap_err()
            .code(),
        tensor_engine_core::ErrorCode::Cancelled
    );
    assert_eq!(read(&mut pipe, &x, 8), [0., 1., 2., 81., 82., 5., 6., 7.]);
    pipe.update_slice_cancellable(&mut x, &patch, plan(8, 6), &ModelRequest::default())
        .unwrap();
    assert_eq!(read(&mut pipe, &x, 8), [0., 1., 2., 81., 82., 5., 81., 82.]);
    pipe.set_budget(0);
    let identity = Arc::as_ptr(&x);
    assert_eq!(
        pipe.update_slice(&mut x, &patch, plan(8, 0))
            .unwrap()
            .peak_bytes,
        0
    );
    assert_eq!(identity, Arc::as_ptr(&x));
    // Consume the pending write without an intervening host fence.
    pipe.set_budget(BUDGET);
    let doubled = pipe
        .submit(
            3,
            "(graph (per_row x Float32) (output (add x x)))"
                .parse()
                .unwrap(),
            &[input(&[8], 1)],
            &[Some(x.clone())],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    assert_eq!(
        doubled.resources.downloaded_bytes + doubled.resources.uploaded_bytes,
        0
    );
    assert_eq!(
        read(&mut pipe, &doubled.buffers[0], 8),
        [162., 164., 4., 162., 164., 10., 162., 164.]
    );
    assert_eq!(
        read(&mut pipe, &x, 8),
        [81., 82., 2., 81., 82., 5., 81., 82.]
    );
}

#[test]
#[cfg_attr(target_os = "linux", ignore = "requires CUDA hardware")]
#[allow(clippy::arc_with_non_send_sync)]
fn byte_patch_and_overlapping_source() {
    let mut gpu = Gpu::new().unwrap();
    let mut x = Arc::new(
        Device::upload(
            &mut gpu,
            BufferView::from_slice(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        )
        .unwrap(),
    );
    let patch =
        Arc::new(Device::upload(&mut gpu, BufferView::from_slice(&[21u8, 22, 23, 24])).unwrap());
    let mut a = upload(&mut gpu, &[0., 1., 2., 3., 4., 5.]);
    let mut pipe = pipeline(gpu);
    let layout = SliceUpdate::new(
        &TensorDescriptor::new(DType::UInt8, [2, 5]),
        &TensorDescriptor::new(DType::UInt8, [2, 2]),
        1,
        1,
        1,
    )
    .unwrap();
    pipe.update_slice(&mut x, &patch, layout).unwrap();
    let mut bytes = [0u8; 10];
    pipe.download_output(&x, &mut MutableBufferView::from_slice(&mut bytes))
        .unwrap();
    assert_eq!(bytes, [1, 21, 22, 4, 5, 6, 23, 24, 9, 10]);
    let view = pipe
        .submit(
            1,
            "(graph (per_row a Float32) (output (slice a 0 1 4)))"
                .parse()
                .unwrap(),
            &[input(&[6], 1)],
            &[Some(a.clone())],
            &[],
            1,
            BUDGET,
        )
        .unwrap();
    let update =
        SliceUpdate::new(&input(&[6], 1).descriptor, &view.descriptors[0], 1, 0, 2).unwrap();
    pipe.update_slice(&mut a, &view.buffers[0], update).unwrap();
    assert_eq!(read(&mut pipe, &a, 6), [0., 1., 1., 2., 3., 4.]);
    assert_eq!(read(&mut pipe, &view.buffers[0], 4), [1., 2., 3., 4.]);
}

#[test]
#[ignore = "resident update benchmark on hardware"]
fn measure_updates() {
    for (rows, h, w, axis, start, len) in [
        (1, 64, 64, 0, 0, 1),
        (1, 257, 129, 0, 17, 63),
        (1, 1024, 1024, 0, 512, 256),
        (1, 4096, 4096, 0, 0, 1),
        (1, 4096, 4096, 0, 2033, 32),
        (1, 4096, 4096, 0, 2048, 2048),
        (1, 1024, 1024, 1, 5, 31),
        (8, 128, 256, 0, 1, 64),
    ] {
        let shape = [h, w];
        let mut small = shape;
        small[axis] = len;
        let args = [input(&shape, rows), input(&small, rows)];
        let layout =
            SliceUpdate::new(&args[0].descriptor, &args[1].descriptor, rows, axis, start).unwrap();
        let mut expr = String::from("p");
        if start > 0 {
            expr = format!("(concat (slice x {axis} 0 {start}) p {axis})");
        }
        let end = start + len;
        if end < shape[axis] {
            expr = format!(
                "(concat {expr} (slice x {axis} {end} {}) {axis})",
                shape[axis] - end
            );
        }
        let graph = format!("(graph (per_row x Float32) (per_row p Float32) (output {expr}))");
        let n = rows * h * w;
        let m = layout.patch_bytes() / 4;
        let original: Vec<_> = (0..n).map(|i| (i % 65521) as f32).collect();
        let patch: Vec<_> = (0..m).map(|i| -1. - (i % 997) as f32).collect();
        let mut expected = original.clone();
        let mut values = patch.iter();
        for (i, x) in expected.iter_mut().enumerate() {
            if (start..end).contains(&(if axis == 0 { i / w % h } else { i % w })) {
                *x = *values.next().unwrap();
            }
        }
        assert!(values.next().is_none());
        let mut modes = ["concat", "exclusive", "concat_view", "view"];
        let rotation = std::env::var("TE_UPDATE_ROTATION")
            .unwrap_or_default()
            .parse::<usize>()
            .unwrap_or(0);
        modes.rotate_left(rotation % 4);
        for mode in modes {
            let mut gpu = Gpu::new().unwrap();
            let mut x = upload(&mut gpu, &original);
            let p = upload(&mut gpu, &patch);
            let mut pipe = pipeline(gpu);
            let _inputs = memory::hold(Space::Device, (m + n) * 4);
            let mut times = vec![];
            let mut counters = None;
            for run in 0..24 {
                // Keep one overlapping row alive across the write.
                let view = mode.ends_with("view").then(|| {
                    pipe.submit(
                        2,
                        format!(
                            "(graph (per_row x Float32) (output (slice x 0 {} 1)))",
                            if axis == 0 { start } else { 0 }
                        )
                        .parse()
                        .unwrap(),
                        &[input(&[rows * h, w], 1)],
                        &[Some(x.clone())],
                        &[],
                        1,
                        BUDGET,
                    )
                    .unwrap()
                });
                pipe.finish().unwrap();
                let row_start = if axis == 0 { start * w } else { 0 };
                let old_view = if run == 0 { &original } else { &expected };
                let g = graph.parse().unwrap();
                memory::reset_peaks();
                let begin = Instant::now();
                let stats = if mode.starts_with("concat") {
                    let mut result = pipe
                        .submit(
                            1,
                            g,
                            &args,
                            &[Some(x.clone()), Some(p.clone())],
                            &[],
                            rows,
                            BUDGET,
                        )
                        .unwrap();
                    x = result.buffers.pop().unwrap();
                    result.resources
                } else {
                    pipe.update_slice(&mut x, &p, layout).unwrap()
                };
                pipe.finish().unwrap();
                let elapsed = begin.elapsed().as_nanos();
                let peak = memory::peak(Space::Device);
                let host = memory::peak(Space::Host);
                if run >= 3 {
                    times.push(elapsed.to_string());
                    let sample = (stats.uploaded_bytes, stats.downloaded_bytes, host, peak);
                    assert_eq!(*counters.get_or_insert(sample), sample);
                }
                if let Some(v) = view {
                    assert!(
                        read(&mut pipe, &v.buffers[0], w) == old_view[row_start..row_start + w]
                    );
                }
                if run == 0 || run == 23 {
                    assert!(read(&mut pipe, &x, n) == expected);
                }
            }
            let (up, down, host, peak) = counters.unwrap();
            println!(
                "update,{mode},{rows},{h},{w},{axis},{start},{len},{up},{down},{host},{peak},{}",
                times.join(",")
            );
        }
    }
}
