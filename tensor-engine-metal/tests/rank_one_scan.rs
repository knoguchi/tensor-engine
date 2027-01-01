//! Compare one ordered dispatch against a chain of single-step dispatches.
#![cfg(target_os = "macos")]
use std::{sync::Arc, time::Instant};
use tensor_engine_core::{BufferView, ErrorCode};
use tensor_engine_metal::{Device, GraphBuffer, RankOneScan};
use tensor_engine_runtime::{Device as _, ResidentSlice};

type Inputs = [Vec<f32>; 6];

fn data([t, b, r, c]: [usize; 4]) -> Inputs {
    let mut seed = 35u32;
    let mut values = |n| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as f32 / u32::MAX as f32 - 0.5) / 4.
            })
            .collect()
    };
    [
        values(b * r * c),
        values(t * b * r),
        values(t * b * c),
        values(t * b * r),
        (0..t * b).map(|i| 0.99 - (i % 5) as f32 * 0.01).collect(),
        (0..t * b).map(|i| (i % 7) as f32 / 7.).collect(),
    ]
}

fn reference([t, b, r, c]: [usize; 4], inputs: &Inputs) -> (Vec<f32>, Vec<f32>) {
    let [initial, k, v, q, d, g] = inputs;
    let mut s = initial.clone();
    let mut y = vec![0.; t * b * c];
    for i in 0..t * b {
        let base = i % b * r * c;
        for col in 0..c {
            let mut p = 0.;
            for row in 0..r {
                let w = &mut s[base + row * c + col];
                *w *= d[i];
                p += k[i * r + row] * *w;
            }
            let correction = g[i] * (v[i * c + col] - p);
            for row in 0..r {
                let w = &mut s[base + row * c + col];
                *w += k[i * r + row] * correction;
                y[i * c + col] += q[i * r + row] * *w;
            }
        }
    }
    (s, y)
}

fn read(dev: &mut Device, buf: &GraphBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_ne_bytes)
        .collect()
}

#[allow(
    clippy::arc_with_non_send_sync,
    reason = "resident slices keep the allocation alive through Arc on a single queue"
)]
fn check(dev: &mut Device, shape: [usize; 4], trials: usize) {
    let [t, b, r, c] = shape;
    let inputs = data(shape);
    let (expected_s, expected_y) = reference(shape, &inputs);
    let [s, k, v, q, d, g] = inputs.each_ref().map(|x| {
        Arc::new(tensor_engine_runtime::Device::upload(dev, BufferView::from_slice(x)).unwrap())
    });
    let op = RankOneScan {
        shape,
        initial: &s,
        key: &k,
        target: &v,
        query: &q,
        decay: &d,
        gain: &g,
    };
    if trials == 1 && t == 1 {
        let mut other = Device::new().unwrap();
        assert_eq!(
            other
                .enqueue_rank_one_scan(RankOneScan { ..op })
                .err()
                .unwrap()
                .code(),
            ErrorCode::InvalidBuffer
        );
    }
    for (invalid, code) in [
        ([0, b, r, c], ErrorCode::ShapeMismatch),
        ([t, b, 129, c], ErrorCode::ShapeMismatch),
        ([t, b, r, c + 1], ErrorCode::InvalidBuffer),
        ([usize::MAX, b, r, c], ErrorCode::SizeOverflow),
    ] {
        assert_eq!(
            dev.enqueue_rank_one_scan(RankOneScan {
                shape: invalid,
                ..op
            })
            .err()
            .unwrap()
            .code(),
            code
        );
    }
    let pieces: Vec<_> = (0..t)
        .map(|i| {
            [(&k, r), (&v, c), (&q, r), (&d, 1), (&g, 1)].map(|(x, width)| {
                let len = b * width * 4;
                match dev
                    .resident_slice(x, i * len..(i + 1) * len)
                    .unwrap()
                    .unwrap()
                {
                    ResidentSlice::View(v) => v,
                    _ => panic!("expected a view"),
                }
            })
        })
        .collect();
    let mut times = [Vec::new(), Vec::new()];
    let mut max_error = 0f32;
    for trial in 0..=trials {
        for mode in [trial % 2, 1 - trial % 2] {
            let mut state = None;
            let mut outputs = Vec::with_capacity(t);
            let before = dev.dispatch_count();
            let start = Instant::now();
            if mode == 0 {
                for [k, v, q, d, g] in &pieces {
                    let (next, y) = dev
                        .enqueue_rank_one_scan(RankOneScan {
                            shape: [1, b, r, c],
                            initial: state.as_ref().unwrap_or(&s),
                            key: k,
                            target: v,
                            query: q,
                            decay: d,
                            gain: g,
                        })
                        .unwrap();
                    state = Some(next);
                    outputs.push(y);
                }
            } else {
                let (next, y) = dev.enqueue_rank_one_scan(RankOneScan { ..op }).unwrap();
                state = Some(next);
                outputs.push(y);
            }
            dev.finish().unwrap();
            if trial > 0 {
                times[mode].push(start.elapsed().as_nanos());
            }
            assert_eq!(dev.dispatch_count() - before, outputs.len() as u64);
            let actual_s = read(dev, &state.unwrap(), b * r * c);
            let actual_y: Vec<_> = outputs
                .iter()
                .flat_map(|x| read(dev, x, t * b * c / outputs.len()))
                .collect();
            for (a, e) in actual_s
                .iter()
                .chain(&actual_y)
                .zip(expected_s.iter().chain(&expected_y))
            {
                let err = (a - e).abs();
                assert!(err < 2e-6, "{shape:?} {a} vs {e}");
                max_error = max_error.max(err);
            }
        }
    }
    assert_eq!(read(dev, &s, b * r * c), inputs[0]);
    let [step, scan] = times.map(|mut v| {
        v.sort_unstable();
        v[trials / 2]
    });
    println!("result,{t},{b},{r},{c},{trials},{step},{scan},{max_error}");
}

#[test]
fn ordered_scan_matches_reference_and_restarts() {
    let mut gpu = Device::new().unwrap();
    for shape in [
        [1, 1, 1, 1],
        [5, 2, 17, 7],
        [13, 3, 33, 17],
        [3, 1, 96, 4],
        [8, 2, 128, 31],
    ] {
        check(&mut gpu, shape, 1);
    }
}

#[test]
#[ignore = "Metal rank-one scan microbenchmark"]
fn scan_latency() {
    let mut gpu = Device::new().unwrap();
    for t in [1, 8, 32, 128] {
        check(&mut gpu, [t, 8, 128, 128], 31);
    }
}
