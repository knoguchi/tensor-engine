//! Compare one finish per step, an ordered graph region and one dense scan.
//! Inputs are already resident. Timings end at completion, before validation.
#![cfg(any(
    target_os = "macos",
    all(target_os = "linux", feature = "cuda", not(feature = "rocm"))
))]

use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, DType, MutableBufferView, TensorBatch, TensorDescriptor};
#[cfg(target_os = "linux")]
use tensor_engine_cuda::{Device as Gpu, GraphBuffer};
#[cfg(target_os = "macos")]
use tensor_engine_metal::{Device as Gpu, GraphBuffer};
use tensor_engine_runtime::{
    Device, EvictionPolicy, RankOneScan, RepeatedRegion, ResidentPipeline,
};

const BODY: &str = "(graph
    (per_row s Float32) (per_row k Float32) (per_row v Float32)
    (per_row q Float32) (per_row d Float32) (per_row g Float32)
    (let* ((scaled (mul s d))
           (pred (matmul (transpose k 0 2 1) scaled))
           (delta (mul g (add v (mul pred -1.0))))
           (next (add scaled (matmul k delta))))
      (output next (matmul q next))))";
const BUDGET: usize = 64 << 20;
type Handle = Arc<GraphBuffer>;

fn read(p: &mut ResidentPipeline<Gpu>, buffer: &GraphBuffer, len: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; len];
    p.download_output(buffer, &mut MutableBufferView::from_slice(&mut out))
        .unwrap();
    out
}

#[allow(clippy::arc_with_non_send_sync)]
fn compare(shape: [usize; 4], every: usize) {
    let [t, b, r, c] = shape;
    let mut gpu = Gpu::new().unwrap();
    let mut upload =
        |x: &[f32]| Arc::new(Device::upload(&mut gpu, BufferView::from_slice(x)).unwrap());
    let initial: Vec<_> = (0..b * r * c).map(|i| (i % 17) as f32 / 128.).collect();
    let s = upload(&initial);
    let templates = [
        [b, r, c],
        [b, r, 1],
        [b, 1, c],
        [b, 1, r],
        [b, 1, 1],
        [b, 1, 1],
    ]
    .map(|dims| TensorBatch {
        descriptor: TensorDescriptor::new(DType::Float32, dims),
        data: BufferView::from_slice(&[] as &[f32]),
        rows: 1,
        is_constant: false,
    });
    let mut steps = vec![Vec::<Handle>::new(); t];
    // Pack the same vectors independently for the dense kernel and graph API.
    let [key, target, query, decay, gain] = std::array::from_fn(|slot| {
        let len = templates[slot + 1].descriptor.byte_size(1).unwrap() / 4;
        let data: Vec<_> = (0..t * len)
            .map(|i| {
                let x = ((i * 37 + slot * 13) % 251) as f32 / 251.;
                match slot {
                    3 => 0.8 + 0.19 * x,
                    4 => 0.25 + 0.4 * x,
                    _ => (x - 0.5) * 0.25,
                }
            })
            .collect();
        for (step, values) in steps.iter_mut().zip(data.chunks_exact(len)) {
            step.push(upload(values));
        }
        upload(&data)
    });
    let region = RepeatedRegion {
        id: 1,
        graph: Arc::new(BODY.parse().unwrap()),
        inputs: &templates,
        rows: 1,
        working_set: 1 << 20,
        sample_every: every,
    };
    let mut p = ResidentPipeline::new(gpu, BUDGET, EvictionPolicy::Lru, 4);
    p.finish().unwrap();
    let mut times = [vec![], vec![], vec![], vec![]];
    let mut reference = None;
    let mut max_error = 0f32;
    // Rotate the first mode each round. Pre-parse graph bodies off the clock.
    for round in 0..12 {
        for j in 0..4 {
            let mode = (j + round) % 4;
            let graphs: Vec<_> = (0..if mode < 2 { t } else { 0 })
                .map(|_| BODY.parse().unwrap())
                .collect();
            let before = p.scan_dispatches();
            let start = Instant::now();
            let (ns, state, outputs) = match mode {
                0 | 1 => {
                    let mut state = s.clone();
                    let mut samples = Vec::new();
                    for (i, (graph, step)) in graphs.into_iter().zip(&steps).enumerate() {
                        let inputs: Vec<_> = std::iter::once(&state)
                            .chain(step)
                            .cloned()
                            .map(Some)
                            .collect();
                        let out = p
                            .submit(1, graph, &templates, &inputs, &[], 1, 1 << 20)
                            .unwrap();
                        if mode == 0 || i + 1 == t {
                            p.finish().unwrap();
                        }
                        state = out.buffers[0].clone();
                        if (i + 1) % every == 0 {
                            samples.push(out.buffers[1].clone());
                        }
                    }
                    (start.elapsed().as_nanos(), state, samples)
                }
                2 => {
                    let out = p
                        .repeat(
                            &region,
                            std::slice::from_ref(&s),
                            steps.iter().map(Vec::as_slice),
                            |_, _, _| Ok(false),
                        )
                        .unwrap();
                    p.finish().unwrap();
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(out.completed, t);
                    assert_eq!(out.samples.len(), t / every);
                    let samples = out
                        .samples
                        .into_iter()
                        .enumerate()
                        .map(|(i, (step, mut ys))| {
                            assert_eq!(step, (i + 1) * every);
                            assert_eq!(ys.len(), 1);
                            ys.pop().unwrap()
                        })
                        .collect();
                    (ns, out.state[0].clone(), samples)
                }
                _ => {
                    let out = p
                        .submit_scan(RankOneScan {
                            shape,
                            initial: &s,
                            key: &key,
                            target: &target,
                            query: &query,
                            decay: &decay,
                            gain: &gain,
                        })
                        .unwrap();
                    p.finish().unwrap();
                    (
                        start.elapsed().as_nanos(),
                        out.buffers[0].clone(),
                        vec![out.buffers[1].clone()],
                    )
                }
            };
            if round >= 3 {
                times[mode].push(ns);
            }
            assert_eq!(
                p.scan_dispatches() - before,
                if mode == 3 { 1 } else { t as u64 }
            );
            let mut values = read(&mut p, &state, initial.len());
            if mode == 3 {
                let all = read(&mut p, &outputs[0], t * b * c);
                for y in all.chunks_exact(b * c).skip(every - 1).step_by(every) {
                    values.extend_from_slice(y);
                }
            } else {
                for y in outputs {
                    values.extend(read(&mut p, &y, b * c));
                }
            }
            let expected = reference.get_or_insert_with(|| values.clone());
            assert_eq!(values.len(), expected.len());
            for (a, b) in values.iter().zip(expected.iter()) {
                let err = (a - b).abs();
                assert!(err < 2e-6, "{shape:?}, mode {mode}: {a} vs {b}");
                max_error = max_error.max(err);
            }
        }
    }
    assert_eq!(read(&mut p, &s, initial.len()), initial);
    let [sequential, queued, ordered, dense] = times.map(|mut ns| {
        ns.sort_unstable();
        ns[ns.len() / 2]
    });
    println!(
        "rank,{t},{b},{r},{c},{every},9,{sequential},{queued},{ordered},{dense},{t},{t},{t},1,{max_error}"
    );
}

#[test]
#[ignore = "requires Metal or CUDA"]
fn ordered_rank_one() {
    for (shape, every) in [
        ([7, 2, 17, 11], 1),
        ([32, 4, 32, 64], 3),
        ([129, 2, 64, 65], 8),
    ] {
        compare(shape, every);
    }
}
