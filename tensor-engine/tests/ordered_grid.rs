//! Five-point diffusion with a time-dependent source on a periodic 2D grid.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{
    BufferView, DType, Element, MutableBufferView, TensorBatch, TensorDescriptor,
};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::Device as Gpu;
#[cfg(target_os = "macos")]
use tensor_engine_metal::Device as Gpu;
use tensor_engine_runtime::{
    Device, EvictionPolicy, RepeatedRegion, ResidentPipeline, ResidentStorage,
};

type Buffer = <Gpu as Device>::Buffer;
const EVERY: usize = 4;

#[allow(clippy::arc_with_non_send_sync)]
fn upload(gpu: &mut Gpu, data: &[impl Element]) -> Arc<Buffer> {
    Arc::new(Device::upload(gpu, BufferView::from_slice(data)).unwrap())
}

fn read(pipe: &mut ResidentPipeline<Gpu>, buf: &Buffer, len: usize) -> Vec<f32> {
    let mut v = vec![0.; len];
    pipe.download_output(buf, &mut MutableBufferView::from_slice(&mut v))
        .unwrap();
    v
}

fn grid(h: usize, w: usize, steps: usize) {
    let n = h * w;
    // Flatten the grid to use the same checked stencil kernels in both modes.
    // The sampled second row is a view of the evolving state, not a copy.
    let src = format!(
        "(graph (per_row x Float32) (per_row west UInt32)
        (per_row east UInt32) (per_row north UInt32) (per_row south UInt32)
        (per_row force Float32)
        (let* ((ew (add (gather x west 0) (gather x east 0)))
               (ns (add (gather x north 0) (gather x south 0)))
               (next (add (add (mul x 0.5) (mul (add ew ns) 0.125)) force)))
            (output next (slice next 0 {w} {w}))))"
    );
    let args: [_; 6] = std::array::from_fn(|i| TensorBatch {
        descriptor: TensorDescriptor::new(
            if (1..5).contains(&i) {
                DType::UInt32
            } else {
                DType::Float32
            },
            [if i == 5 { 1 } else { n }],
        ),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&[] as &[u8]),
    });
    let region = RepeatedRegion {
        id: 1,
        graph: Arc::new(src.parse().unwrap()),
        inputs: &args,
        rows: 1,
        working_set: 16 * n * 4,
        sample_every: EVERY,
    };
    let mut gpu = Gpu::new().unwrap();
    let x: Vec<f32> = (0..n).map(|i| (i * 53 % 257) as f32 / 256.).collect();
    let initial = upload(&mut gpu, &x);
    let maps = [(0, w - 1), (0, 1), (h - 1, 0), (1, 0)].map(|(dy, dx)| {
        let map: Vec<u32> = (0..n)
            .map(|i| (((i / w + dy) % h) * w + (i % w + dx) % w) as u32)
            .collect();
        upload(&mut gpu, &map)
    });
    let mut cpu = vec![x];
    let mut inputs = vec![];
    for t in 1..=steps {
        let force = (t % 13) as f32 / 1024.;
        let mut row = maps.to_vec();
        row.push(upload(&mut gpu, &[force]));
        inputs.push(row);
        // Scalar reference with independent two-dimensional indexing.
        let old = &cpu[t - 1];
        let mut next = vec![0.; n];
        for y in 0..h {
            for x in 0..w {
                let ew = old[y * w + (x + w - 1) % w] + old[y * w + (x + 1) % w];
                let ns = old[(y + h - 1) % h * w + x] + old[(y + 1) % h * w + x];
                next[y * w + x] = old[y * w + x] * 0.5 + (ew + ns) * 0.125 + force;
            }
        }
        cpu.push(next);
    }
    let mut pipe = ResidentPipeline::new(gpu, 128 << 20, EvictionPolicy::Lru, 2).with_fusion();
    let mut elapsed = [vec![], vec![], vec![]];
    let mut max_error = 0f32;
    for trial in 0..12 {
        // Parse outside timing. submit consumes a graph on every call.
        let graphs: Vec<_> = (0..2 * steps).map(|_| src.parse().unwrap()).collect();
        let mut graphs = graphs.into_iter();
        let mut control = None;
        for j in 0..3 {
            let mode = (trial + j) % 3;
            let start = Instant::now();
            let (state, samples) = if mode < 2 {
                let mut state = initial.clone();
                let mut samples = vec![];
                for (i, row) in inputs.iter().enumerate() {
                    let buffers: Vec<_> = std::iter::once(&state)
                        .chain(row)
                        .cloned()
                        .map(Some)
                        .collect();
                    let out = pipe
                        .submit(
                            region.id,
                            graphs.next().unwrap(),
                            &args,
                            &buffers,
                            &[],
                            1,
                            region.working_set,
                        )
                        .unwrap();
                    if mode == 0 || i + 1 == steps {
                        pipe.finish().unwrap();
                    }
                    state = out.buffers[0].clone();
                    if (i + 1).is_multiple_of(EVERY) {
                        samples.push((i + 1, vec![out.buffers[1].clone()]));
                    }
                }
                (state, samples)
            } else {
                let out = pipe
                    .repeat(
                        &region,
                        std::slice::from_ref(&initial),
                        inputs.iter().map(Vec::as_slice),
                        |_, _, _| Ok(false),
                    )
                    .unwrap();
                pipe.finish().unwrap();
                assert_eq!(out.completed, steps);
                (out.state[0].clone(), out.samples)
            };
            if trial >= 3 {
                elapsed[mode].push(start.elapsed().as_nanos());
            }
            assert_eq!(samples.len(), steps / EVERY);
            let mut actual = read(&mut pipe, &state, n);
            let mut expected = cpu[steps].clone();
            for (i, (t, row)) in samples.iter().enumerate() {
                assert_eq!(*t, (i + 1) * EVERY);
                assert_eq!(row.len(), 1);
                assert!(row[0].is_view());
                actual.extend(read(&mut pipe, &row[0], w));
                expected.extend_from_slice(&cpu[*t][w..2 * w]);
            }
            for (v, r) in actual.iter().zip(expected) {
                let error = (v - r).abs();
                assert!(error <= 1e-6, "grid {h}x{w} {v} != {r}");
                max_error = max_error.max(error);
            }
            if let Some(previous) = &control {
                assert_eq!(previous, &actual);
            }
            control = Some(actual);
        }
    }
    // Stop between sample boundaries. Neither the next input nor a spurious
    // final sample may be consumed. Earlier views must survive further steps.
    let mut consumed = 0;
    let mut observed = 0;
    let early = pipe
        .repeat(
            &region,
            std::slice::from_ref(&initial),
            inputs.iter().map(Vec::as_slice).inspect(|_| consumed += 1),
            |_, t, _| {
                observed += 1;
                assert_eq!(t, observed);
                Ok(t == 11)
            },
        )
        .unwrap();
    pipe.finish().unwrap();
    assert_eq!((early.completed, consumed, observed), (11, 11, 11));
    assert_eq!(early.samples.len(), 2);
    assert_eq!(read(&mut pipe, &initial, n), cpu[0]);
    let mut check = |buf: &Buffer, reference: &[f32]| {
        for (value, target) in read(&mut pipe, buf, reference.len()).iter().zip(reference) {
            assert!((value - target).abs() <= 1e-6);
        }
    };
    for ((t, row), expected) in early.samples.into_iter().zip([4, 8]) {
        assert_eq!(t, expected);
        check(&row[0], &cpu[t][w..2 * w]);
    }
    check(&early.state[0], &cpu[11]);
    let [sequential, queued, ordered] = elapsed.map(|mut ns| {
        ns.sort_unstable();
        ns[ns.len() / 2]
    });
    println!("grid,{h},{w},{steps},{EVERY},{sequential},{queued},{ordered},{max_error}");
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn sampled_grid_views_and_early_exit() {
    grid(31, 47, 17);
    grid(192, 256, 64);
}

#[test]
#[ignore = "requires a CUDA or Metal GPU"]
fn stop_on_device_observation_and_retry() {
    let mut gpu = Gpu::new().unwrap();
    let initial = upload(&mut gpu, &[1f32, 2.]);
    let args = [TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, [2]),
        rows: 1,
        is_constant: false,
        data: BufferView::from_slice(&[] as &[u8]),
    }];
    let region=RepeatedRegion{
        id:10,
        graph:Arc::new("(graph (per_row x Float32) (let* ((next (add x x))) (output next (slice next 0 1 1))))".parse().unwrap()),
        inputs:&args, rows:1,working_set:128,sample_every:2
    };
    let mut pipe = ResidentPipeline::with_shared_budget(gpu, 1 << 20, EvictionPolicy::Lru, 2);
    let out = pipe
        .repeat(
            &region,
            std::slice::from_ref(&initial),
            std::iter::repeat_n([].as_slice(), 8),
            |mut boundary, _, out| {
                let mut value = [0f32];
                boundary.download_output(
                    &out.buffers[1],
                    &mut MutableBufferView::from_slice(&mut value),
                )?;
                Ok(value[0] >= 32.)
            },
        )
        .unwrap();
    assert_eq!(out.completed, 4);
    assert_eq!(out.samples.len(), 2);
    let earlier = &out.samples[0].1[0];
    assert_eq!(read(&mut pipe, earlier, 1), [8.]);
    assert_eq!(read(&mut pipe, &out.samples[1].1[0], 1), [32.]);
    // The earlier view's backing allocation is big enough but the view is not.
    assert_eq!(
        pipe.repeat(
            &region,
            std::slice::from_ref(earlier),
            [&[][..]],
            |_, _, _| Ok(false)
        )
        .err()
        .unwrap()
        .code(),
        tensor_engine_core::ErrorCode::InvalidBuffer
    );
    let retry = pipe
        .repeat(&region, &out.state, [&[][..]], |_, _, _| Ok(false))
        .unwrap();
    assert_eq!(read(&mut pipe, &retry.state[0], 2), [32., 64.]);
    assert_eq!(read(&mut pipe, &initial, 2), [1., 2.]);
    assert_eq!(read(&mut pipe, earlier, 1), [8.]);
}
